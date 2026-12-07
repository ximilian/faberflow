"""Master orchestration graph: planning, TDD fan-out, reconciliation."""

from __future__ import annotations

import contextlib
import contextvars
import hashlib
import sys
import traceback
from pathlib import Path
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Send

from faberflow import __version__, git, operations
from faberflow.agents import StructuredOutputError
from faberflow.audit import Activity, AuditHook
from faberflow.contracts import apply_contracts, interface_violations
from faberflow.drivers.test_profiles import TestProfile
from faberflow.graph.runtime import (
    MAX_PLAN_ATTEMPTS,
    Runtime,
    agent_audit_hook,
    logged_master_node,
    thread_config,
)
from faberflow.graph.task_graph import HUMAN_BLOCKER_GATE
from faberflow.harness import GuardedResult, failed_test_ids, run_guarded
from faberflow.merge import structural_merge
from faberflow.paths import (
    INTEGRATION_WORKTREE,
    SETUP_WORKTREE,
    integration_branch,
    repair_branch,
    setup_branch,
    task_branch,
    task_thread_id,
)
from faberflow.policy import (
    AccessPolicy,
    case_plan_errors,
    plan_errors,
)
from faberflow.provider_errors import ProviderRequestError
from faberflow.replan import (
    archive_worktree,
    kept_tasks,
    prior_attempt_text,
    replan_feedback,
    reuse_test_plans,
    superseded_branch,
)
from faberflow.scheduler import select_wave, stranded_tasks
from faberflow.scratchpad import DECISIONS, Scratchpad, ScratchpadError
from faberflow.state import (
    ArchitecturePlan,
    HumanDecision,
    MasterAgentNode,
    MasterPhase,
    MasterRecovery,
    MasterState,
    MasterVerifyNode,
    MergeConflict,
    ProjectContext,
    RecoveryKind,
    Requirements,
    RunOutcome,
    SuiteBaseline,
    TaskDispatch,
    TaskRecord,
    TaskRecovery,
    TaskStatus,
    TDDTaskState,
    TestOutcome,
    TestPlan,
    TestPlanSet,
    TestResult,
    utcnow,
)
from faberflow.tools import _atomic_write, is_dependency_path, read_file
from faberflow.traceback_filter import CHARS_PER_TOKEN

GATE_TASK_APPROVAL = "gate_human_task_approval"
GATE_BLOCKED_TASKS = "gate_blocked_tasks"
GATE_MERGE_CONFLICT = "gate_human_merge_conflict"
GATE_INTEGRATION = "gate_human_integration"
GATE_VERIFICATION = "gate_human_verification"
MASTER_GATES = (
    GATE_TASK_APPROVAL,
    GATE_BLOCKED_TASKS,
    GATE_MERGE_CONFLICT,
    GATE_INTEGRATION,
    GATE_VERIFICATION,
)
GATE_DECISION_FIELD = {
    GATE_TASK_APPROVAL: "task_approval",
    GATE_MERGE_CONFLICT: "conflict_decision",
    GATE_INTEGRATION: "integration_decision",
    GATE_VERIFICATION: "verification_decision",
}
_ACTIVE = (TaskStatus.PENDING, TaskStatus.RUNNING, TaskStatus.BLOCKED)
# A plan extracted after the exploration budget ran out is often a placeholder;
# a retry told only what was invalid would explore the same way and run out
# again.
PLAN_EXHAUSTED_NOTE = (
    "you used your whole exploration budget (tool turns, investigation calls "
    "or time) reading files before answering; read only the files the plan "
    "depends on, then return the complete plan"
)
PLAN_OFFLINE_NOTE = (
    "the previous attempt ran out of exploration budget and answered with "
    "stand-in text; the files it read are included below"
)
ENVIRONMENT_RECOVERIES = (
    RecoveryKind.INFRA,
    RecoveryKind.HALTED,
    RecoveryKind.ENVIRONMENT_ROADBLOCK,
)


def environment_blocked(records: dict[str, TaskRecord]) -> bool:
    """True while a task is paused because tests cannot run at all."""
    return any(
        r.status is TaskStatus.BLOCKED and r.recovery in ENVIRONMENT_RECOVERIES
        for r in records.values()
    )


def current_task_records(state: MasterState) -> dict[str, TaskRecord]:
    """Records of the plan in force; superseded plans' records are ignored."""
    assert state.plan is not None
    current_task_ids = {t.task_id for t in state.plan.tasks}
    return {
        task_id: record
        for task_id, record in state.tasks.items()
        if task_id in current_task_ids
    }


def master_operation(state: MasterState, node: str) -> str:
    """Stable across replays of the same node: the counter is checkpointed."""
    return f"{state.session_id}:{node}:{state.agent_runs}"


def integration_pause(
    guarded: GuardedResult, node: MasterVerifyNode, task_id: str
) -> dict[str, Any] | None:
    pause = guarded.pause()
    if pause is None:
        return None
    kind, reason = pause
    return {
        "latest_test_result": guarded.result,
        "merge_conflict": MergeConflict(
            task_id=task_id, files=list(guarded.changes.paths), details=reason
        ),
        "recovery": MasterRecovery(kind=kind, resume_node=node),
        "route": GATE_MERGE_CONFLICT,
    }


def uncertain_pause(
    state: MasterState,
    node: MasterAgentNode,
    exc: operations.UncertainOperation,
) -> dict[str, Any]:
    return {
        "merge_conflict": MergeConflict(
            task_id=state.current_merge, details=str(exc)
        ),
        "recovery": MasterRecovery(
            kind=RecoveryKind.UNCERTAIN_OPERATION,
            resume_node=node,
            operation=exc.operation,
            attempt=exc.attempt,
        ),
        "route": GATE_MERGE_CONFLICT,
    }


def provider_pause(
    state: MasterState,
    node: MasterAgentNode,
    exc: ProviderRequestError,
) -> dict[str, Any]:
    """A rejection before any tool ran: the gate offers only a retry."""
    return {
        "merge_conflict": MergeConflict(
            task_id=state.current_merge,
            details=f"{exc}. The agent made no edits; retry runs it again.",
        ),
        "recovery": MasterRecovery(
            kind=RecoveryKind.PROVIDER_REJECTED, resume_node=node
        ),
        "route": GATE_MERGE_CONFLICT,
    }


def regression_since(
    baseline: SuiteBaseline,
    candidate: TestResult,
    profile: TestProfile,
) -> list[str]:
    """Failing tests the candidate reports that the baseline did not.

    A failure present in both runs is not a regression: the base branch was
    already red there, and setup must not pretend the stubs caused it.

    Comparing outcomes alone is wrong in both directions. A new project has no
    tests before the first task writes them, so `NO_TESTS` is the normal
    baseline and must not read as a regression. Conversely, a run that reports
    no ids at all (a collection error, a crash before the summary, output over
    the byte ceiling) cannot be compared by id, so its outcome is compared
    instead.
    """
    if candidate.outcome is TestOutcome.PASSED:
        return []
    ids = profile.failed_test_ids(candidate.output)
    if ids:
        return sorted(ids - set(baseline.failing))
    if candidate.outcome is baseline.outcome:
        # Nothing to compare but the verdict itself, and it did not move.
        return []
    return [f"<{candidate.outcome.value}>"]


def baseline_diagnostics(
    baseline: SuiteBaseline,
    new_failures: list[str],
    touched: list[str] | tuple[str, ...] = (),
) -> str:
    """Explain a setup regression in the terms a planner can act on."""
    lines = [
        "Applying the interface contracts made the test suite fail. The "
        "stubs changed modules that existing tests pin, so the plan must "
        "either stop changing them or own the tests it invalidates.",
        "",
        f"Base commit {baseline.commit[:12]} outcome: {baseline.outcome}.",
    ]
    if touched:
        lines.append(
            "Stubbed contract modules: " + ", ".join(f"`{m}`" for m in touched)
        )
    if baseline.failing:
        lines.append(
            "Already failing before the stubs (not counted): "
            + ", ".join(f"`{t}`" for t in baseline.failing)
        )
    lines.append(
        "New failures introduced by the stubs: "
        + ", ".join(f"`{t}`" for t in new_failures)
    )
    lines.append(
        "Remove or adjust only the contract on the module that the failing "
        "tests pin (for example, drop a package facade `__init__.py` contract "
        "when an existing public-API test pins its `__all__`, and let the "
        "facade task update both `__init__.py` and that test). Keep contracts "
        "on other existing modules whose new methods, properties or types "
        "the builder's tests will call. If a contract extends a module's "
        "public API, the task that owns that module must also own the test "
        "asserting it, and that task must merge before any other change to "
        "the module."
    )
    return "\n".join(lines)


def unmerged_owners(
    failing: frozenset[str], plan: ArchitecturePlan, merged: list[str]
) -> list[tuple[str, str]]:
    """(test id, owning task) pairs whose owner is still waiting to merge.

    Reconciliation may only write modules of *merged* tasks. When a failing
    test belongs to a task still in the merge queue, no amount of work inside
    the merged modules can change that test, so the run is unrecoverable by
    that agent. Detecting it here turns three expensive attempts into one
    actionable message.
    """
    pending: dict[str, str] = {}
    for task in plan.tasks:
        if task.task_id in merged:
            continue
        for rel in task.test_files:
            pending[rel] = task.task_id
    found: list[tuple[str, str]] = []
    for test_id in sorted(failing):
        rel = test_id.split("::", 1)[0]
        owner = pending.get(rel)
        if owner is not None:
            found.append((test_id, owner))
    return found


def inspected_files(
    paths: list[str], config: RunnableConfig, budget_tokens: int
) -> str:
    """Contents of files an exhausted planner read, within a token budget.

    Read through the `read_file` tool so the path guards stay the agent's own.
    """
    budget = budget_tokens * CHARS_PER_TOKEN
    parts: list[str] = []
    used = 0
    for path in paths:
        if is_dependency_path(path):
            continue
        try:
            content = str(read_file.invoke({"filepath": path}, config=config))
        except Exception:  # nosec B112  unreadable now: the plan can do without it
            continue
        content = content[:budget]
        if used + len(content) > budget:
            continue
        used += len(content)
        parts.append(f"### `{path}`\n```\n{content}\n```")
    return "\n\n".join(parts)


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
                "recovery": None,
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
        pending = values.get("recovery")
        recovery = (
            TaskRecovery.model_validate(pending).kind if pending else None
        )
    else:
        reason = ""
        status = TaskStatus(values.get("status", TaskStatus.FAILED))
        recovery = None
    return record.model_copy(
        update={
            "status": status,
            "error": reason,
            "recovery": recovery,
            "summary": values.get("summary", ""),
            "accepted_commit": (
                values["build_commit"] if status is TaskStatus.COMPLETED else ""
            ),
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

    def hook(state: MasterState, source: str) -> AuditHook:
        return agent_audit_hook(
            rt.audit(state.session_id),
            source,
            master_operation(state, source),
        )

    def log_decision(
        state: MasterState, gate: str, decision: HumanDecision, **context: Any
    ) -> None:
        rt.audit(state.session_id).master(
            "human_decision",
            gate=gate,
            action=decision.action,
            feedback=decision.feedback,
            **context,
        )

    # ------------------------------------------------------------ planning

    def context_resolver(state: MasterState) -> dict[str, Any]:
        planning_base = git.resolve_commit(root, rt.config.git.base_branch)
        rt.audit(state.session_id).master(
            "session_start",
            faberflow=__version__,
            python=sys.version.split()[0],
            objective=state.objective,
            planning_base=planning_base,
            config=rt.config.model_dump(mode="json"),
        )
        return {
            "context": resolve_context(rt),
            "planning_base": planning_base,
            "phase": MasterPhase.PLANNING,
        }

    def business_analyst(state: MasterState) -> dict[str, Any]:
        context = state.context
        assert context is not None
        audit = hook(state, "business_analyst")
        _requirements, done = operations.run_once(
            root,
            master_operation(state, "business_analyst"),
            lambda: rt.suite.business_analyst(state.objective, context, audit),
            lambda requirements: requirements.model_dump(mode="json"),
            read_only=True,
            audit=audit,
        )
        return {
            "requirements": Requirements.model_validate(done),
            "agent_runs": state.agent_runs + 1,
        }

    def software_architect(state: MasterState) -> dict[str, Any]:
        """One bounded, journaled planning attempt per node run."""
        context, requirements = state.context, state.requirements
        assert context is not None and requirements is not None
        audit = hook(state, "software_architect")
        feedback = state.plan_feedback
        if state.plan_diagnostics:
            feedback = (
                f"{feedback}\n\nThe previous plan was invalid:\n"
                f"{state.plan_diagnostics}"
            ).strip()

        def design() -> dict[str, Any]:
            tool_config = rt.tool_config(
                root,
                # Planning never writes; the setup branch owns stubs.
                AccessPolicy.read_only("architect"),
            )
            try:
                if state.plan_inspected:
                    run = rt.suite.software_architect_offline(
                        state.objective,
                        context,
                        requirements,
                        feedback,
                        inspected_files(
                            state.plan_inspected,
                            tool_config,
                            limits.planning_working_set_tokens,
                        ),
                        tool_config,
                        audit,
                        previous_plan=state.plan,
                    )
                else:
                    run = rt.suite.software_architect(
                        state.objective,
                        context,
                        requirements,
                        feedback,
                        tool_config,
                        audit,
                        previous_plan=state.plan,
                    )
            except StructuredOutputError as exc:
                return {"errors": exc.errors}
            assert run.output is not None
            return {
                "plan": run.output.model_dump(mode="json"),
                **(
                    {"exhausted": True, "files_read": run.files_read}
                    if run.outcome is RunOutcome.EXHAUSTED
                    else {}
                ),
            }

        _attempt, done = operations.run_once(
            root,
            master_operation(state, "software_architect"),
            design,
            lambda attempt: attempt,
            read_only=True,
            audit=audit,
        )
        progress: dict[str, Any] = {
            "agent_runs": state.agent_runs + 1,
            "plan_inspected": [],
        }
        plan = (
            ArchitecturePlan.model_validate(done["plan"])
            if "plan" in done
            else None
        )
        # Not journaled: a toolchain error must not rerun the model.
        errors = (
            plan_errors(plan, rt.driver, context.file_tree, root=root)
            if plan is not None
            else done["errors"]
        )
        exhausted = bool(done.get("exhausted"))
        if plan is not None and not errors:
            return {
                **progress,
                "plan": plan,
                "plan_attempts": 0,
                "plan_exhausted_retries": 0,
                "plan_diagnostics": "",
                "test_plans": [],
                "test_plan_attempts": 0,
                "replan_kept": {},
                "route": "test_planner",
            }
        read = [
            p for p in done.get("files_read", []) if not is_dependency_path(p)
        ]
        if exhausted and read and state.plan_exhausted_retries == 0:
            rt.audit(state.session_id).master(
                "plan_offline_retry", files=read, reasons=errors
            )
            return {
                **progress,
                "plan_exhausted_retries": 1,
                "plan_inspected": read,
                "plan_diagnostics": "\n".join(
                    f"- {e}" for e in [PLAN_OFFLINE_NOTE, *errors]
                ),
                "route": "software_architect",
            }
        if exhausted:
            errors = [PLAN_EXHAUSTED_NOTE, *errors]
        attempts = state.plan_attempts + 1
        update = {
            **progress,
            "plan_attempts": attempts,
            "plan_diagnostics": "\n".join(f"- {e}" for e in errors),
        }
        if attempts < MAX_PLAN_ATTEMPTS:
            return {**update, "route": "software_architect"}
        return {
            **update,
            "plan": None,
            "task_approval": None,
            "phase": MasterPhase.AWAITING_APPROVAL,
            "route": GATE_TASK_APPROVAL,
        }

    def test_planner(state: MasterState) -> dict[str, Any]:
        """Plan each task's test cases: the reference its tests must meet."""
        plan, requirements = state.plan, state.requirements
        assert plan is not None and requirements is not None
        audit = hook(state, "test_planner")

        def design() -> dict[str, Any]:
            try:
                feedback = "\n\n".join(
                    filter(None, [state.plan_feedback, state.plan_diagnostics])
                )
                if state.rejected_test_plans:
                    feedback += (
                        "\n\nPreviously rejected cases:\n"
                        + TestPlanSet(
                            plans=state.rejected_test_plans
                        ).model_dump_json()
                    )
                run = rt.suite.test_planner(
                    state.objective,
                    requirements,
                    plan,
                    feedback,
                    rt.tool_config(
                        root, AccessPolicy.read_only("test_planner")
                    ),
                    audit,
                )
            except StructuredOutputError as exc:
                return {"errors": exc.errors}
            assert run.output is not None
            return {"test_plans": run.output.model_dump(mode="json")}

        _attempt, done = operations.run_once(
            root,
            master_operation(state, "test_planner"),
            design,
            lambda attempt: attempt,
            read_only=True,
            audit=audit,
        )
        progress: dict[str, Any] = {"agent_runs": state.agent_runs + 1}
        plans: list[TestPlan] = []
        if "test_plans" in done:
            plans = TestPlanSet.model_validate(done["test_plans"]).plans
            if state.superseded_plan is not None:
                plans = reuse_test_plans(
                    state.superseded_plan,
                    state.superseded_test_plans,
                    plan,
                    plans,
                )
            errors = case_plan_errors(plan, plans)
        else:
            errors = list(done["errors"])
        if not errors:
            kept = (
                kept_tasks(
                    state.superseded_plan,
                    state.superseded_test_plans,
                    plan,
                    plans,
                    state.carry_commits,
                )
                if state.superseded_plan is not None
                else {}
            )
            return {
                **progress,
                "test_plans": plans,
                "replan_kept": kept,
                "test_plan_attempts": 0,
                "plan_diagnostics": "",
                "task_approval": None,
                "phase": MasterPhase.AWAITING_APPROVAL,
                "route": GATE_TASK_APPROVAL,
            }
        attempts = state.test_plan_attempts + 1
        update = {
            **progress,
            "test_plan_attempts": attempts,
            "plan_diagnostics": "\n".join(f"- {e}" for e in errors),
        }
        if attempts < MAX_PLAN_ATTEMPTS:
            return {**update, "route": "test_planner"}
        # The gate shows the plan without test plans; approval is refused
        # until a re-plan produces valid ones.
        return {
            **update,
            "test_plans": [],
            "task_approval": None,
            "phase": MasterPhase.AWAITING_APPROVAL,
            "route": GATE_TASK_APPROVAL,
        }

    def phase_setup(state: MasterState) -> dict[str, Any]:
        """Verify the stubs on the session's setup branch, then commit them.

        The operation id derives from the checkpointed plan, so a replay after
        a crash finds the earlier commit by its trailer instead of redoing it.

        Contracts are applied *uncommitted* and the suite is compared with a
        baseline taken before them. A stub that breaks an existing test is a
        planning defect, not an integration problem: committing it would make
        the first merge fail on a test no task touched, and reconciliation
        cannot repair it because the affected files belong to other tasks.
        Nothing is committed on that path, so the setup branch stays exactly at
        `planning_base` and a re-plan can reuse this worktree.
        """
        assert state.plan is not None and state.planning_base
        digest = hashlib.sha256(state.plan.model_dump_json().encode())
        for test_plan in state.test_plans:
            digest.update(test_plan.model_dump_json().encode())
        operation = f"{state.session_id}:setup:{digest.hexdigest()[:16]}"
        wt = rt.worktrees.ensure(
            rt.paths.setup_worktree(state.session_id),
            setup_branch(state.session_id, prefix),
            state.planning_base,
        )
        head = git.head_commit(wt)
        if git.commit_operation(wt) == operation:
            return {
                "base_commit": head,
                "setup_commit": head,
                "route": "dispatch",
            }
        if head != state.planning_base:
            raise RuntimeError(
                f"setup branch in {wt} has unexpected commits; "
                "inspect it before resuming"
            )
        allowed = {c.module_path for c in state.plan.contracts} | set(
            rt.driver.case_marker_files
        )
        stray = sorted(set(git.changed_paths(wt)) - allowed)
        if stray:
            raise RuntimeError(
                f"setup worktree {wt} has unexpected changes: "
                f"{', '.join(stray)}"
            )

        # Baseline and candidate must be measured against the same commit, so
        # take the baseline once and reuse it while the tree is still clean.
        baseline = state.setup_baseline
        baseline_op = f"{operation}:baseline"
        if baseline is None:
            saved = operations.completed(wt, baseline_op)
            if saved is not None:
                baseline = SuiteBaseline.model_validate(saved)
        if baseline is None or baseline.commit != state.planning_base:
            if git.changed_paths(wt):
                raise RuntimeError(
                    f"restore {wt} before measuring the setup baseline"
                )
            before = run_guarded(
                rt.test_runner(),
                wt,
                list(rt.driver.default_test_target),
                hook(state, "phase_setup"),
            )
            paused = integration_pause(before, "phase_setup", "")
            if paused is not None:
                paused["recovery"].worktree = str(wt)
                return paused
            base = rt.config.git.base_branch
            if before.result.failed_before_tests:
                # Every task would fail the same way before writing a line,
                # and its agent could not fix it (the broken file is not
                # theirs), so stop before spending any tokens. The planning
                # base is pinned, so the fix goes on the base branch and the
                # session starts again.
                return {
                    "latest_test_result": before.result,
                    "phase": MasterPhase.ABORTED,
                    "error": (
                        f"The existing test suite on {base} cannot run "
                        f"({before.result.outcome.value}), so no task could "
                        "verify its work. Fix the repository (for example a "
                        "stale conftest or fixture that imports removed "
                        f"code), commit it to {base} and start the session "
                        f"again.\n\n{before.result.output}"
                    ),
                    "route": END,
                }
            baseline = SuiteBaseline(
                commit=state.planning_base,
                outcome=before.result.outcome,
                failing=sorted(
                    failed_test_ids(before.result, rt.driver.test_profile)
                ),
            )
            operations.record(wt, baseline_op, baseline.model_dump(mode="json"))

        touched = apply_contracts(rt.driver, wt, state.plan.contracts)
        marker_files = rt.driver.case_marker_setup(wt)
        for rel, content in marker_files.items():
            _atomic_write(wt / rel, content)
        if git.changed_paths(wt):
            after = run_guarded(
                rt.test_runner(),
                wt,
                list(rt.driver.default_test_target),
                hook(state, "phase_setup"),
            )
            paused = integration_pause(after, "phase_setup", "")
            if paused is not None:
                paused["recovery"].worktree = str(wt)
                git.restore_paths(wt, git.changed_paths(wt))
                return {**paused, "setup_baseline": baseline}
            new_failures = regression_since(
                baseline, after.result, rt.driver.test_profile
            )
            if new_failures:
                # Leave the worktree exactly as the plan expects it: a re-plan
                # reuses this branch and must not find stray edits.
                git.restore_paths(wt, git.changed_paths(wt))
                attempts = state.setup_attempts + 1
                diag = baseline_diagnostics(baseline, new_failures, touched)
                update: dict[str, Any] = {
                    "setup_baseline": baseline,
                    "plan_diagnostics": diag,
                    "setup_attempts": attempts,
                    "latest_test_result": after.result,
                }
                if attempts < MAX_PLAN_ATTEMPTS:
                    # Keep the setup regression in `plan_feedback` so a failed
                    # revision attempt inside `software_architect` does not
                    # overwrite the reason `state.plan` is being revised.
                    return {
                        **update,
                        "plan_feedback": diag,
                        "plan_attempts": 0,
                        "plan_exhausted_retries": 0,
                        "plan_diagnostics": "",
                        "route": "software_architect",
                    }
                return {
                    **update,
                    "plan": None,
                    "task_approval": None,
                    "phase": MasterPhase.AWAITING_APPROVAL,
                    "route": GATE_TASK_APPROVAL,
                }

        message = git.with_operation(
            "chore(faberflow): pre-stub interface contracts "
            f"[{state.session_id}]",
            operation,
        )
        changed = git.changed_paths(wt)
        sha = (
            git.commit_all(wt, message, paths=changed)
            if touched or changed
            else None
        ) or head
        return {
            "base_commit": sha,
            "setup_commit": sha,
            "setup_baseline": baseline,
            "route": "dispatch",
        }

    def gate_human_task_approval(state: MasterState) -> dict[str, Any]:
        decision = state.task_approval
        if decision is None:
            return {"route": GATE_TASK_APPROVAL}
        log_decision(
            state,
            GATE_TASK_APPROVAL,
            decision,
            plan_tasks=[t.task_id for t in state.plan.tasks]
            if state.plan
            else None,
        )
        if decision.action == "approve":
            if state.plan is None or case_plan_errors(
                state.plan, state.test_plans
            ):
                return {"task_approval": None, "route": GATE_TASK_APPROVAL}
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
                "route": "phase_setup",
            }
        if decision.action == "abort":
            return {"phase": MasterPhase.ABORTED, "route": END}
        # Reject or retry: a fresh, bounded planning cycle with this feedback.
        return {
            "plan": None,
            "rejected_test_plans": state.test_plans,
            "test_plans": [],
            "plan_feedback": decision.feedback,
            "plan_attempts": 0,
            "plan_exhausted_retries": 0,
            "plan_diagnostics": "",
            "task_approval": None,
            "route": "software_architect",
        }

    # ---------------------------------------------------------- execution

    def dispatch_or_route(state: MasterState) -> list[Send] | str:
        assert state.plan is not None
        # `state.tasks` accumulates across every plan version a session has
        # gone through (rejected/retried plans are never purged, so their
        # records stay around for `faberflow status`/history). Routing
        # decisions must only look at tasks that belong to the plan actually
        # in force, or an orphaned record stuck at a non-terminal status from
        # an earlier, superseded plan would block this session forever.
        current_tasks = current_task_records(state)
        if environment_blocked(current_tasks):
            # Tests cannot run: starting more work would only burn LLM calls.
            # Finished work is still merged, because a blocked task may be
            # waiting on exactly that work.
            if any(
                r.status is TaskStatus.COMPLETED and t not in state.merged
                for t, r in current_tasks.items()
            ):
                return "prepare_reconciliation"
            return GATE_BLOCKED_TASKS
        wave = select_wave(state.plan.tasks, state.tasks, limits.max_fan_out)
        if wave:
            return [
                Send(
                    "run_task",
                    TaskDispatch(
                        session_id=state.session_id,
                        task=t,
                        contracts=state.plan.contracts,
                        test_plan=next(
                            (
                                p
                                for p in state.test_plans
                                if p.task_id == t.task_id
                            ),
                            None,
                        ),
                        base_commit=state.base_commit,
                        dependency_commits=[
                            state.tasks[dep].accepted_commit
                            for dep in t.depends_on
                        ],
                        carry_commit=state.replan_kept.get(t.task_id, ""),
                        prior_attempt=(
                            ""
                            if t.task_id in state.replan_kept
                            else state.prior_attempts.get(t.task_id, "")
                        ),
                    ),
                )
                for t in wave
            ]
        stranded = stranded_tasks(state.plan.tasks, state.tasks)
        if any(
            r.status in _ACTIVE and task_id not in stranded
            for task_id, r in current_tasks.items()
        ):
            return GATE_BLOCKED_TASKS
        return "prepare_reconciliation"

    def after_setup(state: MasterState) -> list[Send] | str:
        # A stub that broke the suite sends the plan back for repair; setup
        # never dispatches in that case, and the checkpointed route is the
        # only record of why it went back.
        if state.route in (
            "software_architect",
            GATE_TASK_APPROVAL,
            GATE_MERGE_CONFLICT,
            END,
        ):
            return state.route
        return dispatch_or_route(state)

    def run_task(state: TaskDispatch) -> dict[str, Any]:
        dispatch = state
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
        thread_id = task_thread_id(dispatch.session_id, task_id)
        config: RunnableConfig = thread_config(thread_id)
        log.master(
            "task_dispatch",
            task_id=task_id,
            thread_id=thread_id,
            activity=Activity("🚀", "Starting task worktree"),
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
                    test_plan=dispatch.test_plan,
                    worktree_path=str(worktree),
                    branch=branch,
                    dependency_commits=dispatch.dependency_commits,
                    carry_commit=dispatch.carry_commit,
                    feedback=(
                        prior_attempt_text(
                            root,
                            dispatch.prior_attempt,
                            dispatch.task,
                            limits.working_set_tokens * CHARS_PER_TOKEN,
                        )
                        if dispatch.prior_attempt
                        else ""
                    ),
                )
            # A fresh context isolates the child thread from the parent's
            # checkpoint namespace.
            contextvars.Context().run(task_graph.invoke, payload, config)
            final = child_record(task_graph, dispatch.session_id, record)
        except Exception as exc:  # isolate failures to this task's thread
            log.master(
                "task_error",
                task_id=task_id,
                error=f"{type(exc).__name__}: {exc}",
                traceback=traceback.format_exc(),
            )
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

    def after_blocked_gate(state: MasterState) -> list[Send] | str:
        if state.replan_request is not None:
            return "prepare_replan"
        return dispatch_or_route(state)

    def prepare_replan(state: MasterState) -> dict[str, Any]:
        """Archive the superseded plan's work and send the architect back.

        Every worktree of the session is archived on a numbered `superseded`
        branch (uncommitted work included) and every task thread is dropped,
        so the revised plan starts from clean worktrees. Nothing is lost:
        finished tasks the revised plan keeps are replayed from their
        accepted commits, and rebuilt tasks see their previous attempt.
        Each step is idempotent, so a replay after a crash converges.
        """
        request = state.replan_request
        assert request is not None and state.plan is not None
        replan = state.replans + 1
        current = current_task_records(state)
        carry = {
            task_id: record.accepted_commit
            for task_id, record in current.items()
            if record.status is TaskStatus.COMPLETED and record.accepted_commit
        }
        log = rt.audit(state.session_id)
        prior: dict[str, str] = {}
        for task in state.plan.tasks:
            task_id = task.task_id
            head = archive_worktree(
                rt.worktrees,
                root,
                rt.paths.task_worktree(state.session_id, task_id),
                task_branch(state.session_id, task_id, prefix),
                superseded_branch(state.session_id, task_id, replan, prefix),
                f"wip({task_id}): superseded by re-plan {replan}",
            )
            if head:
                prior[task_id] = head
            rt.worktrees.remove(
                rt.paths.repair_worktree(state.session_id, task_id),
                delete_branch=repair_branch(state.session_id, task_id, prefix),
            )
            if checkpointer is not None:
                checkpointer.delete_thread(
                    task_thread_id(state.session_id, task_id)
                )
            rt.halts.clear(state.session_id, task_id)
            notes = Scratchpad(
                rt.paths.task_scratchpad(state.session_id, task_id)
            )
            notes.clear_roadblock()
            if notes.path.is_file():
                with contextlib.suppress(ScratchpadError):
                    notes.update(
                        DECISIONS,
                        f"- Plan revised (re-plan {replan}): notes above "
                        "describe the superseded plan.",
                        append=True,
                    )
        for name, path, branch in (
            (
                SETUP_WORKTREE,
                rt.paths.setup_worktree(state.session_id),
                setup_branch(state.session_id, prefix),
            ),
            (
                INTEGRATION_WORKTREE,
                rt.paths.integration_worktree(state.session_id),
                integration_branch(state.session_id, prefix),
            ),
        ):
            archive_worktree(
                rt.worktrees,
                root,
                path,
                branch,
                superseded_branch(state.session_id, name, replan, prefix),
                f"wip: superseded by re-plan {replan}",
            )
        log.master(
            "replan",
            replan=replan,
            task_id=request.task_id,
            reason=request.reason,
            feedback=request.feedback,
            finished=sorted(carry),
            archived=prior,
        )
        superseded = {
            task_id: record.model_copy(
                update={
                    "status": TaskStatus.PENDING,
                    "accepted_commit": "",
                    "error": "",
                    "recovery": None,
                    "summary": f"superseded by re-plan {replan}",
                    "updated_at": utcnow(),
                }
            )
            for task_id, record in current.items()
        }
        return {
            "replan_request": None,
            "replans": replan,
            # A fix the human committed on the base branch is planned on.
            "planning_base": git.resolve_commit(
                root, rt.config.git.base_branch
            ),
            "context": resolve_context(rt),
            "superseded_plan": state.plan,
            "superseded_test_plans": state.test_plans,
            "carry_commits": carry,
            "prior_attempts": prior,
            "replan_kept": {},
            "tasks": superseded,
            "plan_feedback": replan_feedback(
                request, state.plan, sorted(carry)
            ),
            "plan_attempts": 0,
            "plan_exhausted_retries": 0,
            "plan_diagnostics": "",
            "plan_inspected": [],
            "rejected_test_plans": [],
            "test_plan_attempts": 0,
            "setup_attempts": 0,
            "base_commit": "",
            "setup_commit": "",
            "integration_branch": "",
            "integration_path": "",
            "merge_queue": [],
            "merged": [],
            "current_merge": "",
            "merge_conflict": None,
            "conflict_decision": None,
            "verification_decision": None,
            "integration_decision": None,
            "recovery": None,
            "reconcile_retries": 0,
            "verified_commit": "",
            "task_approval": None,
            "phase": MasterPhase.PLANNING,
            "route": "software_architect",
        }

    # ------------------------------------------------------ reconciliation

    def prepare_reconciliation(state: MasterState) -> dict[str, Any]:
        assert state.plan is not None
        # Same scoping as dispatch_or_route: only the plan in force can fail
        # this session. A FAILED record orphaned by an earlier, superseded
        # plan must not abort a session whose current plan succeeded.
        current_task_ids = {t.task_id for t in state.plan.tasks}
        failed = sorted(
            t
            for t, r in state.tasks.items()
            if t in current_task_ids and r.status is TaskStatus.FAILED
        )
        if failed:
            return {
                "phase": MasterPhase.ABORTED,
                "error": f"tasks failed or were aborted: {', '.join(failed)}",
                "route": END,
            }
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
        message = f"merge({task_id}): integrate into {state.integration_branch}"
        merge_err = ""
        proc_ok = True
        try:
            git.start_merge(wt, state.tasks[task_id].accepted_commit)
        except git.GitError as exc:
            proc_ok = False
            merge_err = exc.stderr.strip()
        unresolved: list[str] = []
        details = ""
        if not proc_ok:
            conflicts = git.conflicted_files(wt)
            if not conflicts:
                reason = f": {merge_err}" if merge_err else ""
                unresolved, details = (
                    ["<merge failed>"],
                    f"git merge failed without file conflicts{reason}",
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
        guarded = run_guarded(
            rt.test_runner(),
            wt,
            list(rt.driver.default_test_target),
            hook(state, "run_unit_tests"),
        )
        paused = integration_pause(
            guarded, "run_unit_tests", state.current_merge
        )
        if paused is not None:
            return paused
        result = guarded.result
        update: dict[str, Any] = {"latest_test_result": result}
        if result.outcome is TestOutcome.PASSED:
            if state.merge_queue:
                return {**update, "route": "task_fan_in"}
            if environment_blocked(current_task_records(state)):
                return {**update, "route": GATE_BLOCKED_TASKS}
            return {
                **update,
                "route": "technical_writer",
                "phase": MasterPhase.DOCUMENTING,
            }
        assert state.plan is not None
        failing = failed_test_ids(result, rt.driver.test_profile)
        blocked = unmerged_owners(failing, state.plan, state.merged)
        if blocked:
            # Reconciliation can only write modules of already-merged tasks,
            # so a failure owned by a queued task is out of its reach. Say so
            # once instead of spending the retry budget proving it.
            owners = sorted({owner for _, owner in blocked})
            conflict = MergeConflict(
                task_id=owners[0],
                files=sorted({test.split("::", 1)[0] for test, _ in blocked}),
                details=(
                    "The failing tests belong to tasks that have not merged "
                    f"yet ({', '.join(owners)}), so reconciliation cannot "
                    "change them: it may only write modules of merged tasks. "
                    "Merge the accepted commits into the integration "
                    "worktree first, then resume:\n"
                    + "\n".join(
                        f"git merge {state.tasks[owner].accepted_commit}"
                        for owner in owners
                    )
                    + "\n"
                    + "\n".join(
                        f"- {test} -> {owner}" for test, owner in blocked
                    )
                ),
            )
            return {
                **update,
                "merge_conflict": conflict,
                "route": GATE_MERGE_CONFLICT,
            }
        if state.reconcile_retries >= limits.max_reconcile_retries:
            conflict = MergeConflict(
                task_id=state.current_merge,
                files=sorted({test.split("::", 1)[0] for test in failing}),
                details=(
                    f"Unit tests still failing after {state.reconcile_retries} "
                    "reconciliation attempts.\n"
                    + "\n".join(f"- {test}" for test in sorted(failing))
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
        test_output = state.latest_test_result.output
        wt = Path(state.integration_path)
        merged_tasks = [state.plan.task(t) for t in state.merged]
        policy = AccessPolicy.for_paths(
            "reconciliation",
            {m for t in merged_tasks for m in t.mutates_modules},
        )
        operation = master_operation(state, "reconciliation")
        audit = hook(state, "reconciliation")
        try:
            operations.run_once(
                wt,
                operation,
                lambda: rt.suite.reconciliation(
                    merged_tasks,
                    test_output,
                    rt.tool_config(wt, policy),
                    audit,
                ),
                lambda _run: {},
                audit=audit,
            )
        except operations.UncertainOperation as exc:
            return uncertain_pause(state, "reconciliation_agent", exc)
        except ProviderRequestError as exc:
            return provider_pause(state, "reconciliation_agent", exc)
        progress = {"agent_runs": state.agent_runs + 1}
        changed = git.changed_paths(wt)
        unexpected = policy.unexpected(changed)
        if unexpected:
            conflict = MergeConflict(
                task_id=state.current_merge,
                files=unexpected,
                details="Changes outside the merged tasks' owned modules; "
                "revert them in the integration worktree and resume.",
            )
            return {
                **progress,
                "merge_conflict": conflict,
                "route": GATE_MERGE_CONFLICT,
            }
        # Uncommitted reconciliation edits are compared with the merged HEAD.
        violations = interface_violations(
            rt.driver,
            wt,
            policy.writable,
            state.plan.contracts,
            git.head_commit(wt),
        )
        if violations:
            rt.audit(state.session_id).master(
                "contract_violation",
                node="reconciliation_agent",
                violations=violations,
            )
            conflict = MergeConflict(
                task_id=state.current_merge,
                files=sorted({v.split(":", 1)[0] for v in violations}),
                details="Reconciliation broke the module interface:\n"
                + "\n".join(f"- {v}" for v in violations)
                + "\nRestore it in the integration worktree and resume.",
            )
            return {
                **progress,
                "merge_conflict": conflict,
                "route": GATE_MERGE_CONFLICT,
            }
        git.commit_all(
            wt,
            git.with_operation(
                "fix(faberflow): reconcile integration seams "
                f"({state.current_merge})",
                operation,
            ),
            paths=changed,
        )
        return {
            **progress,
            "reconcile_retries": state.reconcile_retries + 1,
            "route": "run_unit_tests",
        }

    def gate_human_merge_conflict(state: MasterState) -> dict[str, Any]:
        decision = state.conflict_decision
        if decision is None:
            return {"route": GATE_MERGE_CONFLICT}
        log_decision(
            state,
            GATE_MERGE_CONFLICT,
            decision,
            recovery=state.recovery,
            conflict=state.merge_conflict,
        )
        if decision.action == "abort":
            return {
                "conflict_decision": None,
                "phase": MasterPhase.ABORTED,
                "route": END,
            }
        recovery = state.recovery
        wt = Path(
            (recovery.worktree if recovery else "") or state.integration_path
        )
        if recovery is not None and (
            recovery.kind is RecoveryKind.UNCERTAIN_OPERATION
        ):
            if decision.action != "retry":
                return {"conflict_decision": None, "route": GATE_MERGE_CONFLICT}
            operations.authorize_retry(wt, recovery.operation, recovery.attempt)
            return {
                "conflict_decision": None,
                "merge_conflict": None,
                "recovery": None,
                "route": recovery.resume_node,
            }
        if recovery is not None:
            dirty = git.changed_paths(wt)
            if not dirty and not git.merge_in_progress(wt):
                return {
                    "conflict_decision": None,
                    "merge_conflict": None,
                    "recovery": None,
                    "route": recovery.resume_node,
                }
            base = state.merge_conflict or MergeConflict(
                task_id=state.current_merge
            )
            details = (
                "The integration worktree has uncommitted changes; restore "
                "them (or commit an intended fix yourself), then resume."
            )
            return {
                "conflict_decision": None,
                "route": GATE_MERGE_CONFLICT,
                "merge_conflict": base.model_copy(
                    update={"files": dirty, "details": details}
                ),
            }
        problem = ""
        accepted = (
            state.tasks[state.current_merge].accepted_commit
            if state.current_merge
            else ""
        )
        if git.merge_in_progress(wt):
            problem = (
                "A merge is still in progress in the integration worktree; "
                "commit or abort it."
            )
        elif accepted and not git.is_ancestor(wt, accepted):
            problem = (
                f"Commit {accepted} is not merged into the integration "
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

    def technical_writer(state: MasterState) -> dict[str, Any]:
        plan = state.plan
        assert plan is not None
        wt = Path(state.integration_path)
        policy = AccessPolicy.for_docs("technical_writer")
        operation = master_operation(state, "technical_writer")
        audit = hook(state, "technical_writer")
        try:
            _run, done = operations.run_once(
                wt,
                operation,
                lambda: rt.suite.technical_writer(
                    plan,
                    state.requirements,
                    rt.tool_config(wt, policy),
                    audit,
                ),
                lambda r: {"summary": r.summary},
                audit=audit,
            )
        except operations.UncertainOperation as exc:
            return uncertain_pause(state, "technical_writer", exc)
        except ProviderRequestError as exc:
            return provider_pause(state, "technical_writer", exc)
        progress = {"agent_runs": state.agent_runs + 1}
        changed = git.changed_paths(wt)
        unexpected = policy.unexpected(changed)
        if unexpected:
            conflict = MergeConflict(
                task_id=state.current_merge,
                files=unexpected,
                details="The technical writer changed non-documentation "
                "files; revert them in the integration worktree and resume.",
            )
            return {
                **progress,
                "merge_conflict": conflict,
                "route": GATE_MERGE_CONFLICT,
            }
        git.commit_all(
            wt,
            git.with_operation(
                "docs(faberflow): synchronise documentation "
                f"[{state.session_id}]",
                operation,
            ),
            paths=changed,
        )
        return {
            **progress,
            "docs_summary": done["summary"],
            "route": "final_verification",
        }

    def final_verification(state: MasterState) -> dict[str, Any]:
        wt = Path(state.integration_path)
        dirty = git.changed_paths(wt)
        if dirty:
            conflict = MergeConflict(
                task_id=state.current_merge,
                files=dirty,
                details="Uncommitted changes in the integration worktree; "
                "commit or revert them and resume.",
            )
            return {"merge_conflict": conflict, "route": GATE_MERGE_CONFLICT}
        head = git.head_commit(wt)
        test_args = (
            rt.test_runner(),
            wt,
            list(rt.driver.default_test_target),
            hook(state, "final_verification"),
        )
        guarded = run_guarded(*test_args)
        paused = integration_pause(
            guarded, "final_verification", state.current_merge
        )
        if paused is not None:
            return paused
        if guarded.result.outcome is not TestOutcome.PASSED:
            # One rerun separates a flaky test from a real failure; both runs
            # stay in the audit log.
            guarded = run_guarded(*test_args)
            paused = integration_pause(
                guarded, "final_verification", state.current_merge
            )
            if paused is not None:
                return paused
        result = guarded.result
        if result.outcome is not TestOutcome.PASSED:
            return {
                "latest_test_result": result,
                "verification_decision": None,
                "route": GATE_VERIFICATION,
            }
        return {
            "latest_test_result": result,
            "verified_commit": head,
            "integration_decision": None,
            "phase": MasterPhase.AWAITING_INTEGRATION,
            "route": GATE_INTEGRATION,
        }

    def gate_human_verification(state: MasterState) -> dict[str, Any]:
        decision = state.verification_decision
        if decision is None:
            return {"route": GATE_VERIFICATION}
        log_decision(
            state,
            GATE_VERIFICATION,
            decision,
            verified_commit=state.verified_commit,
        )
        if decision.action == "abort":
            return {
                "verification_decision": None,
                "phase": MasterPhase.ABORTED,
                "route": END,
            }
        return {"verification_decision": None, "route": "final_verification"}

    def gate_human_integration(state: MasterState) -> dict[str, Any]:
        decision = state.integration_decision
        if decision is None:
            return {"route": GATE_INTEGRATION}
        log_decision(
            state,
            GATE_INTEGRATION,
            decision,
            verified_commit=state.verified_commit,
        )
        if decision.action != "approve":
            return {"phase": MasterPhase.ABORTED, "route": END}
        wt = Path(state.integration_path)
        if git.head_commit(wt) != state.verified_commit or git.changed_paths(
            wt
        ):
            # The approved tree changed after verification: verify again.
            return {"integration_decision": None, "route": "final_verification"}
        return {"approved_commit": state.verified_commit, "route": "finalize"}

    def finalize(state: MasterState) -> dict[str, Any]:
        return {"phase": MasterPhase.COMPLETED}

    graph = StateGraph(MasterState)
    nodes = {
        "context_resolver": (
            context_resolver,
            Activity("🧭", "Inspecting repository context"),
        ),
        "business_analyst": (
            business_analyst,
            Activity("📋", "Analyzing requirements"),
        ),
        "software_architect": (
            software_architect,
            Activity("🏛️", "Designing architecture & task plan"),
        ),
        "phase_setup": (
            phase_setup,
            Activity("🧱", "Committing interface contract stubs"),
        ),
        "test_planner": (
            test_planner,
            Activity("🧭", "Planning test cases"),
        ),
        GATE_TASK_APPROVAL: (
            gate_human_task_approval,
            Activity("🚦", "Applying task approval"),
        ),
        "task_barrier": (
            task_barrier,
            Activity("🔄", "Synchronising task wave"),
        ),
        GATE_BLOCKED_TASKS: (
            gate_blocked_tasks,
            Activity("⏸️", "Checking blocked tasks"),
        ),
        "prepare_replan": (
            prepare_replan,
            Activity("🗺️", "Archiving work for a plan revision"),
        ),
        "prepare_reconciliation": (
            prepare_reconciliation,
            Activity("📦", "Preparing integration worktree"),
        ),
        "task_fan_in": (
            task_fan_in,
            Activity("🔀", "Selecting next task to integrate"),
        ),
        "structural_merge": (
            structural_merge_node,
            Activity("🔀", "Merging task branch into integration"),
        ),
        "run_unit_tests": (
            run_unit_tests,
            Activity("🧪", "Running integration unit tests"),
        ),
        "reconciliation_agent": (
            reconciliation_agent,
            Activity("🩹", "Reconciling integration seams"),
        ),
        GATE_MERGE_CONFLICT: (
            gate_human_merge_conflict,
            Activity("🚦", "Applying conflict resolution"),
        ),
        GATE_INTEGRATION: (
            gate_human_integration,
            Activity("🚦", "Applying integration approval"),
        ),
        GATE_VERIFICATION: (
            gate_human_verification,
            Activity("🚦", "Applying verification decision"),
        ),
        "technical_writer": (
            technical_writer,
            Activity("📚", "Updating architecture documentation"),
        ),
        "final_verification": (
            final_verification,
            Activity("✅", "Running final verification suite"),
        ),
        "finalize": (
            finalize,
            Activity("🏁", "Finalizing session"),
        ),
    }
    for name, (fn, activity) in nodes.items():
        graph.add_node(name, logged_master_node(rt, name, fn, activity))
    graph.add_node("run_task", run_task)

    def by_route(state: MasterState) -> str:
        return state.route

    dispatch_targets = [
        "run_task",
        GATE_BLOCKED_TASKS,
        "prepare_reconciliation",
    ]
    # Setup verifies the stubs, so it may also send the plan back for repair.
    setup_targets = [
        *dispatch_targets,
        "software_architect",
        GATE_TASK_APPROVAL,
        GATE_MERGE_CONFLICT,
        END,
    ]
    graph.add_edge(START, "context_resolver")
    graph.add_edge("context_resolver", "business_analyst")
    graph.add_edge("business_analyst", "software_architect")
    graph.add_conditional_edges(
        "software_architect",
        by_route,
        [GATE_TASK_APPROVAL, "software_architect", "test_planner"],
    )
    graph.add_conditional_edges(
        "test_planner",
        by_route,
        [GATE_TASK_APPROVAL, "test_planner"],
    )
    graph.add_conditional_edges(
        GATE_TASK_APPROVAL,
        by_route,
        ["phase_setup", "software_architect", GATE_TASK_APPROVAL, END],
    )
    graph.add_conditional_edges("phase_setup", after_setup, setup_targets)
    graph.add_edge("run_task", "task_barrier")
    graph.add_conditional_edges(
        "task_barrier", dispatch_or_route, dispatch_targets
    )
    graph.add_conditional_edges(
        GATE_BLOCKED_TASKS,
        after_blocked_gate,
        [*dispatch_targets, "prepare_replan"],
    )
    graph.add_conditional_edges(
        "prepare_replan", by_route, ["software_architect"]
    )
    graph.add_conditional_edges(
        "prepare_reconciliation",
        by_route,
        ["task_fan_in", "run_unit_tests", END],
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
            "technical_writer",
            "reconciliation_agent",
            GATE_MERGE_CONFLICT,
            GATE_BLOCKED_TASKS,
        ],
    )
    graph.add_conditional_edges(
        "reconciliation_agent",
        by_route,
        ["run_unit_tests", GATE_MERGE_CONFLICT],
    )
    graph.add_conditional_edges(
        GATE_MERGE_CONFLICT,
        by_route,
        [
            "phase_setup",
            "run_unit_tests",
            "final_verification",
            "reconciliation_agent",
            "technical_writer",
            GATE_MERGE_CONFLICT,
            END,
        ],
    )
    graph.add_conditional_edges(
        "technical_writer",
        by_route,
        ["final_verification", GATE_MERGE_CONFLICT],
    )
    graph.add_conditional_edges(
        "final_verification",
        by_route,
        [GATE_INTEGRATION, GATE_VERIFICATION, GATE_MERGE_CONFLICT],
    )
    graph.add_conditional_edges(
        GATE_VERIFICATION,
        by_route,
        ["final_verification", GATE_VERIFICATION, END],
    )
    graph.add_conditional_edges(
        GATE_INTEGRATION,
        by_route,
        ["finalize", "final_verification", GATE_INTEGRATION, END],
    )
    graph.add_edge("finalize", END)
    return graph.compile(
        checkpointer=checkpointer, interrupt_before=list(MASTER_GATES)
    )
