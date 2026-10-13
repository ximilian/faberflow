"""Master orchestration graph: planning, TDD fan-out, reconciliation."""

from __future__ import annotations

import contextvars
from pathlib import Path
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Send

from faberflow import git
from faberflow.agents import AuditHook
from faberflow.graph.runtime import (
    Runtime,
    logged_master_node,
    task_audit_hook,
    thread_config,
)
from faberflow.graph.task_graph import HUMAN_BLOCKER_GATE
from faberflow.merge import structural_merge
from faberflow.paths import integration_branch, task_branch, task_thread_id
from faberflow.scheduler import select_wave
from faberflow.state import (
    MasterPhase,
    MasterState,
    MergeConflict,
    ProjectContext,
    TaskDispatch,
    TaskRecord,
    TaskStatus,
    TDDTaskState,
    TestOutcome,
    utcnow,
)
from faberflow.tools import ToolRuntime

GATE_TASK_APPROVAL = "gate_human_task_approval"
GATE_BLOCKED_TASKS = "gate_blocked_tasks"
GATE_MERGE_CONFLICT = "gate_human_merge_conflict"
GATE_INTEGRATION = "gate_human_integration"
MASTER_GATES = (
    GATE_TASK_APPROVAL,
    GATE_BLOCKED_TASKS,
    GATE_MERGE_CONFLICT,
    GATE_INTEGRATION,
)
GATE_DECISION_FIELD = {
    GATE_TASK_APPROVAL: "task_approval",
    GATE_MERGE_CONFLICT: "conflict_decision",
    GATE_INTEGRATION: "integration_decision",
}
_ACTIVE = (TaskStatus.PENDING, TaskStatus.RUNNING, TaskStatus.BLOCKED)


def _read(path: Path, limit: int = 20_000) -> str:
    return path.read_text(encoding="utf-8")[:limit] if path.is_file() else ""


def resolve_context(rt: Runtime) -> ProjectContext:
    return ProjectContext(
        language=rt.config.language.name,
        readme=_read(rt.paths.readme),
        architecture_doc=_read(rt.paths.architecture_doc),
        style_guide=rt.prompts.style_guide(),
        file_tree=git.ls_files(rt.paths.root),
    )


def apply_contract_stubs(
    rt: Runtime, root: Path, state: MasterState
) -> list[str]:
    """Pre-stub every shared interface contract; never overwrite symbols."""
    assert state.plan is not None
    tool_rt = ToolRuntime(root.resolve(), rt.driver)
    touched: list[str] = []
    for contract in state.plan.contracts:
        path = tool_rt.resolve(contract.module_path)
        if path.exists():
            source = path.read_text(encoding="utf-8")
            updated = rt.driver.ensure_stub(
                source, contract.symbol, contract.stub_code
            )
            if updated == source:
                continue
        else:
            header = rt.driver.new_file_header(root, path)
            updated = header + contract.stub_code.strip() + "\n"
        rt.driver.check_syntax(updated, contract.module_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            rt.driver.format(updated, contract.module_path, root),
            encoding="utf-8",
        )
        touched.append(contract.module_path)
    return touched


def child_record(
    task_graph: CompiledStateGraph, session_id: str, record: TaskRecord
) -> TaskRecord:
    snapshot = task_graph.get_state(
        thread_config(task_thread_id(session_id, record.task_id))
    )
    values: dict[str, Any] = snapshot.values or {}
    if not values:
        return record.model_copy(
            update={
                "status": TaskStatus.PENDING,
                "error": "",
                "updated_at": utcnow(),
            }
        )
    if snapshot.next:
        errors = [
            str(t.error) for t in snapshot.tasks if getattr(t, "error", None)
        ]
        reason = values.get("blocker_reason") or (
            errors[0] if errors else f"paused at {snapshot.next[0]}"
        )
        status = TaskStatus.BLOCKED
    else:
        reason = ""
        status = TaskStatus(values.get("status", TaskStatus.FAILED))
    return record.model_copy(
        update={
            "status": status,
            "error": reason,
            "summary": values.get("summary", ""),
            "updated_at": utcnow(),
        }
    )


def build_master_graph(
    rt: Runtime,
    task_graph: CompiledStateGraph,
    checkpointer: BaseCheckpointSaver | None,
) -> CompiledStateGraph:
    limits = rt.limits
    prefix = rt.config.git.branch_prefix
    root = rt.paths.root

    def hook(
        state: MasterState, agent: str, task_id: str = "master"
    ) -> AuditHook:
        return task_audit_hook(rt.audit(state.session_id), agent, task_id)

    # ------------------------------------------------------------ planning

    def context_resolver(state: MasterState) -> dict[str, Any]:
        return {"context": resolve_context(rt), "phase": MasterPhase.PLANNING}

    def business_analyst(state: MasterState) -> dict[str, Any]:
        assert state.context is not None
        return {
            "requirements": rt.suite.business_analyst(
                state.objective, state.context, hook(state, "business_analyst")
            )
        }

    def software_architect(state: MasterState) -> dict[str, Any]:
        assert state.context is not None and state.requirements is not None
        plan = rt.suite.software_architect(
            state.objective,
            state.context,
            state.requirements,
            state.plan_feedback,
            rt.tool_config(root),
            hook(state, "software_architect"),
        )
        return {"plan": plan, "task_approval": None}

    def phase_setup(state: MasterState) -> dict[str, Any]:
        base = rt.config.git.base_branch
        if git.current_branch(root) != base:
            raise RuntimeError(
                f"PhaseSetup must run on {base!r}; "
                "checkout it in the sandbox and resume."
            )
        if git.run_git(
            root, "status", "--porcelain", "--untracked-files=no"
        ).strip():
            raise RuntimeError(
                "the base branch has uncommitted changes; "
                "commit or stash them and resume."
            )
        touched = apply_contract_stubs(rt, root, state)
        message = (
            "chore(faberflow): pre-stub interface contracts "
            f"[{state.session_id}]"
        )
        sha = git.commit_all(root, message, paths=touched) if touched else None
        return {
            "base_commit": sha or git.head_commit(root),
            "setup_commit": sha or "",
            "phase": MasterPhase.AWAITING_APPROVAL,
        }

    def gate_human_task_approval(state: MasterState) -> dict[str, Any]:
        decision = state.task_approval
        if decision is None:
            return {"route": GATE_TASK_APPROVAL}
        if decision.action == "approve":
            assert state.plan is not None
            records = {
                t.task_id: TaskRecord(
                    task_id=t.task_id,
                    branch=task_branch(state.session_id, t.task_id, prefix),
                    worktree_path=str(
                        rt.paths.task_worktree(state.session_id, t.task_id)
                    ),
                )
                for t in state.plan.tasks
            }
            return {
                "tasks": records,
                "phase": MasterPhase.EXECUTING,
                "route": "dispatch",
            }
        if state.setup_commit:
            git.revert(root, state.setup_commit)
        if decision.action == "abort":
            return {
                "phase": MasterPhase.ABORTED,
                "route": END,
                "setup_commit": "",
            }
        return {
            "plan_feedback": decision.feedback,
            "task_approval": None,
            "setup_commit": "",
            "route": "software_architect",
        }

    # ---------------------------------------------------------- execution

    def dispatch_or_route(state: MasterState) -> list[Send] | str:
        assert state.plan is not None
        wave = select_wave(state.plan.tasks, state.tasks, limits.max_fan_out)
        if wave:
            return [
                Send(
                    "run_task",
                    TaskDispatch(
                        session_id=state.session_id,
                        task=t,
                        contracts=state.plan.contracts,
                        base_commit=state.base_commit,
                    ),
                )
                for t in wave
            ]
        if any(r.status in _ACTIVE for r in state.tasks.values()):
            return GATE_BLOCKED_TASKS
        return "prepare_reconciliation"

    def after_approval(state: MasterState) -> list[Send] | str:
        return (
            dispatch_or_route(state)
            if state.route == "dispatch"
            else state.route
        )

    def run_task(dispatch: TaskDispatch) -> dict[str, Any]:
        task_id = dispatch.task.task_id
        log = rt.audit(dispatch.session_id)
        branch = task_branch(dispatch.session_id, task_id, prefix)
        worktree = rt.paths.task_worktree(dispatch.session_id, task_id)
        record = TaskRecord(
            task_id=task_id,
            branch=branch,
            worktree_path=str(worktree),
            status=TaskStatus.RUNNING,
        )
        config: RunnableConfig = thread_config(
            task_thread_id(dispatch.session_id, task_id)
        )
        log.master(
            "task_dispatch",
            task_id=task_id,
            thread_id=config["configurable"]["thread_id"],
        )
        try:
            snapshot = task_graph.get_state(config)
            if snapshot.values and snapshot.next == (HUMAN_BLOCKER_GATE,):
                return {
                    "tasks": {
                        task_id: child_record(
                            task_graph, dispatch.session_id, record
                        )
                    }
                }
            payload: TDDTaskState | None = None
            if not snapshot.values:
                rt.worktrees.ensure(worktree, branch, dispatch.base_commit)
                payload = TDDTaskState(
                    session_id=dispatch.session_id,
                    task=dispatch.task,
                    contracts=dispatch.contracts,
                    worktree_path=str(worktree),
                    branch=branch,
                )
            # A fresh context isolates the child thread from the parent's
            # checkpoint namespace.
            contextvars.Context().run(task_graph.invoke, payload, config)
            final = child_record(task_graph, dispatch.session_id, record)
        except Exception as exc:  # isolate failures to this task's thread
            final = record.model_copy(
                update={
                    "status": TaskStatus.BLOCKED,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
        log.master(
            "task_settled",
            task_id=task_id,
            status=final.status,
            error=final.error,
        )
        return {"tasks": {task_id: final}}

    def task_barrier(state: MasterState) -> dict[str, Any]:
        return {}

    def gate_blocked_tasks(state: MasterState) -> dict[str, Any]:
        refreshed = {
            task_id: child_record(task_graph, state.session_id, record)
            for task_id, record in state.tasks.items()
            if record.status
            in (TaskStatus.BLOCKED, TaskStatus.RUNNING, TaskStatus.FAILED)
        }
        return {"tasks": refreshed}

    # ------------------------------------------------------ reconciliation

    def prepare_reconciliation(state: MasterState) -> dict[str, Any]:
        assert state.plan is not None
        branch = integration_branch(state.session_id, prefix)
        path = rt.worktrees.ensure(
            rt.paths.integration_worktree(state.session_id),
            branch,
            state.base_commit,
        )
        queue = [
            t.task_id
            for t in state.plan.tasks
            if state.tasks[t.task_id].status is TaskStatus.COMPLETED
            and t.task_id not in state.merged
        ]
        return {
            "integration_branch": branch,
            "integration_path": str(path),
            "merge_queue": queue,
            "phase": MasterPhase.RECONCILING,
            "route": "task_fan_in" if queue else "run_unit_tests",
        }

    def task_fan_in(state: MasterState) -> dict[str, Any]:
        return {
            "current_merge": state.merge_queue[0],
            "merge_queue": state.merge_queue[1:],
            "reconcile_retries": 0,
            "merge_conflict": None,
        }

    def structural_merge_node(state: MasterState) -> dict[str, Any]:
        wt = Path(state.integration_path)
        task_id = state.current_merge
        branch = state.tasks[task_id].branch
        message = f"merge({task_id}): integrate into {state.integration_branch}"
        proc_ok = True
        try:
            git.run_git(wt, "merge", "--no-ff", "--no-commit", branch)
        except git.GitError:
            proc_ok = False
        unresolved: list[str] = []
        details = ""
        if not proc_ok:
            conflicts = git.conflicted_files(wt)
            if not conflicts:
                unresolved, details = (
                    ["<merge failed>"],
                    "git merge failed without file conflicts",
                )
            for rel in conflicts:
                if not rt.driver.handles(rel):
                    unresolved.append(rel)
                    continue
                outcome = structural_merge(
                    rt.driver,
                    rel,
                    git.show_stage(wt, 1, rel),
                    git.show_stage(wt, 2, rel),
                    git.show_stage(wt, 3, rel),
                )
                if not outcome.clean or outcome.source is None:
                    unresolved.append(rel)
                    symbols = ", ".join(outcome.conflicts)
                    details += f"{rel}: conflicting symbols {symbols}\n"
                    continue
                (wt / rel).write_text(
                    rt.driver.format(outcome.source, rel, wt), encoding="utf-8"
                )
                git.run_git(wt, "add", "--", rel)
        if unresolved:
            if git.merge_in_progress(wt):
                git.run_git(wt, "merge", "--abort")
            conflict = MergeConflict(
                task_id=task_id, files=unresolved, details=details.strip()
            )
            return {"merge_conflict": conflict, "route": GATE_MERGE_CONFLICT}
        if git.merge_in_progress(wt):
            git.commit_merge(wt, message)
        return {"merged": [*state.merged, task_id], "route": "run_unit_tests"}

    def run_unit_tests(state: MasterState) -> dict[str, Any]:
        wt = Path(state.integration_path)
        result = rt.test_runner().run(wt, list(rt.driver.default_test_target))
        update: dict[str, Any] = {"latest_test_result": result}
        if result.outcome in (TestOutcome.PASSED, TestOutcome.NO_TESTS):
            if state.merge_queue:
                return {**update, "route": "task_fan_in"}
            return {
                **update,
                "route": GATE_INTEGRATION,
                "phase": MasterPhase.AWAITING_INTEGRATION,
            }
        if state.reconcile_retries >= limits.max_reconcile_retries:
            conflict = MergeConflict(
                task_id=state.current_merge,
                details=(
                    f"Unit tests still failing after {state.reconcile_retries} "
                    "reconciliation attempts."
                ),
            )
            return {
                **update,
                "merge_conflict": conflict,
                "route": GATE_MERGE_CONFLICT,
            }
        return {**update, "route": "reconciliation_agent"}

    def reconciliation_agent(state: MasterState) -> dict[str, Any]:
        assert state.plan is not None and state.latest_test_result is not None
        wt = Path(state.integration_path)
        merged_tasks = [state.plan.task(t) for t in state.merged]
        rt.suite.reconciliation(
            merged_tasks,
            state.latest_test_result.output,
            rt.tool_config(wt),
            hook(state, "reconciliation", state.current_merge or "integration"),
        )
        git.commit_all(
            wt,
            f"fix(faberflow): reconcile integration seams "
            f"({state.current_merge})",
        )
        return {
            "reconcile_retries": state.reconcile_retries + 1,
            "route": "run_unit_tests",
        }

    def gate_human_merge_conflict(state: MasterState) -> dict[str, Any]:
        decision = state.conflict_decision
        if decision is None:
            return {"route": GATE_MERGE_CONFLICT}
        if decision.action == "abort":
            return {
                "conflict_decision": None,
                "phase": MasterPhase.ABORTED,
                "route": END,
            }
        wt = Path(state.integration_path)
        problem = ""
        branch = (
            state.tasks[state.current_merge].branch
            if state.current_merge
            else ""
        )
        if git.merge_in_progress(wt):
            problem = (
                "A merge is still in progress in the integration worktree; "
                "commit or abort it."
            )
        elif branch and not git.is_ancestor(wt, branch):
            problem = (
                f"Branch {branch} is not merged into the integration "
                "branch yet."
            )
        if problem:
            base = state.merge_conflict or MergeConflict(
                task_id=state.current_merge
            )
            return {
                "conflict_decision": None,
                "route": GATE_MERGE_CONFLICT,
                "merge_conflict": base.model_copy(update={"details": problem}),
            }
        git.commit_all(
            wt, f"fix(faberflow): human resolution for {state.current_merge}"
        )
        merged = list(state.merged)
        if state.current_merge and state.current_merge not in merged:
            merged.append(state.current_merge)
        return {
            "conflict_decision": None,
            "merge_conflict": None,
            "merged": merged,
            "reconcile_retries": 0,
            "route": "run_unit_tests",
        }

    def gate_human_integration(state: MasterState) -> dict[str, Any]:
        decision = state.integration_decision
        if decision is None:
            return {"route": GATE_INTEGRATION}
        if decision.action == "approve":
            return {
                "phase": MasterPhase.DOCUMENTING,
                "route": "technical_writer",
            }
        return {"phase": MasterPhase.ABORTED, "route": END}

    def technical_writer(state: MasterState) -> dict[str, Any]:
        assert state.plan is not None
        wt = Path(state.integration_path)
        run = rt.suite.technical_writer(
            state.plan,
            state.requirements,
            rt.tool_config(wt),
            hook(state, "technical_writer"),
        )
        git.commit_all(
            wt,
            f"docs(faberflow): synchronise documentation [{state.session_id}]",
        )
        return {"docs_summary": run.output.summary if run.output else ""}

    def finalize(state: MasterState) -> dict[str, Any]:
        return {"phase": MasterPhase.COMPLETED}

    graph = StateGraph(MasterState)
    nodes = {
        "context_resolver": context_resolver,
        "business_analyst": business_analyst,
        "software_architect": software_architect,
        "phase_setup": phase_setup,
        GATE_TASK_APPROVAL: gate_human_task_approval,
        "task_barrier": task_barrier,
        GATE_BLOCKED_TASKS: gate_blocked_tasks,
        "prepare_reconciliation": prepare_reconciliation,
        "task_fan_in": task_fan_in,
        "structural_merge": structural_merge_node,
        "run_unit_tests": run_unit_tests,
        "reconciliation_agent": reconciliation_agent,
        GATE_MERGE_CONFLICT: gate_human_merge_conflict,
        GATE_INTEGRATION: gate_human_integration,
        "technical_writer": technical_writer,
        "finalize": finalize,
    }
    for name, fn in nodes.items():
        graph.add_node(name, logged_master_node(rt, name, fn))
    graph.add_node("run_task", run_task)

    def by_route(state: MasterState) -> str:
        return state.route

    dispatch_targets = [
        "run_task",
        GATE_BLOCKED_TASKS,
        "prepare_reconciliation",
    ]
    graph.add_edge(START, "context_resolver")
    graph.add_edge("context_resolver", "business_analyst")
    graph.add_edge("business_analyst", "software_architect")
    graph.add_edge("software_architect", "phase_setup")
    graph.add_edge("phase_setup", GATE_TASK_APPROVAL)
    graph.add_conditional_edges(
        GATE_TASK_APPROVAL,
        after_approval,
        [*dispatch_targets, "software_architect", GATE_TASK_APPROVAL, END],
    )
    graph.add_edge("run_task", "task_barrier")
    graph.add_conditional_edges(
        "task_barrier", dispatch_or_route, dispatch_targets
    )
    graph.add_conditional_edges(
        GATE_BLOCKED_TASKS, dispatch_or_route, dispatch_targets
    )
    graph.add_conditional_edges(
        "prepare_reconciliation", by_route, ["task_fan_in", "run_unit_tests"]
    )
    graph.add_edge("task_fan_in", "structural_merge")
    graph.add_conditional_edges(
        "structural_merge", by_route, ["run_unit_tests", GATE_MERGE_CONFLICT]
    )
    graph.add_conditional_edges(
        "run_unit_tests",
        by_route,
        [
            "task_fan_in",
            GATE_INTEGRATION,
            "reconciliation_agent",
            GATE_MERGE_CONFLICT,
        ],
    )
    graph.add_edge("reconciliation_agent", "run_unit_tests")
    graph.add_conditional_edges(
        GATE_MERGE_CONFLICT,
        by_route,
        ["run_unit_tests", GATE_MERGE_CONFLICT, END],
    )
    graph.add_conditional_edges(
        GATE_INTEGRATION, by_route, ["technical_writer", GATE_INTEGRATION, END]
    )
    graph.add_edge("technical_writer", "finalize")
    graph.add_edge("finalize", END)
    return graph.compile(
        checkpointer=checkpointer, interrupt_before=list(MASTER_GATES)
    )
