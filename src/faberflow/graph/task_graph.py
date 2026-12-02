"""Per-task TDD subgraph: one builder run, deterministic checks, a review.

A single builder agent owns the task end to end (tests, implementation,
refactor), so it keeps the context behind its own tests and may correct them
as the implementation teaches it more. What it may *not* do is decide it is
done: `verify_task` re-checks scope, interface, case coverage and the tests
without a model, and `review_task` has an independent reader judge whether
the tests and the code are real. Either can send the same task back to the
builder with a precise reason; the scratchpad carries its memory across runs.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from pathlib import Path
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from faberflow import git, operations
from faberflow.agents import (
    DEADLINE_NOTE,
    INVESTIGATION_NOTE,
    OUTPUT_TRUNCATED_NOTE,
    AgentRun,
    StructuredOutputError,
)
from faberflow.agents.runner import OVERFLOW_NOTE, STALLED_NOTE
from faberflow.audit import Activity, AuditHook
from faberflow.contracts import interface_violations
from faberflow.drivers import ASTParseError
from faberflow.graph.runtime import Runtime, agent_audit_hook, logged_task_node
from faberflow.graph.task_evidence import (
    baseline_test_sources,
    review_brief,
    run_stub_control,
    test_sources,
)
from faberflow.harness import (
    BuilderTestPaused,
    GuardedResult,
    describe_test_run,
    run_guarded,
)
from faberflow.paths import PathSecurityError, resolve_in_root
from faberflow.policy import AccessPolicy
from faberflow.provider_errors import ProviderRequestError
from faberflow.scratchpad import (
    DECISIONS,
    ROADBLOCKS,
    Scratchpad,
    ScratchpadError,
)
from faberflow.state import (
    UNOWNED_FILE_TIP,
    AgentStopCause,
    RecoveryKind,
    Roadblock,
    RunOutcome,
    TaskAgentNode,
    TaskRecovery,
    TaskReviewVerdict,
    TaskStatus,
    TaskVerifyNode,
    TDDTaskState,
    TestOutcome,
    TestResult,
)
from faberflow.test_cases import coverage_errors, untagged_tests
from faberflow.tools import RUN_TESTS_KEY, SCRATCHPAD_KEY

HUMAN_BLOCKER_GATE = "human_blocker_gate"
# Fed back after a run that hit its limits and still failed verification.
EXHAUSTED_NOTE = (
    "Your previous run stopped at its tool-call limit before finishing. "
    "Continue from your scratchpad and make the required edits early instead "
    "of re-reading files.\n\n"
)
# The runner stops early when it can name the cause; the retry must say which,
# because "hit the limit" and "looped on files you already had" need different
# corrections from the agent.
EXHAUSTED_CAUSE_NOTES = {
    STALLED_NOTE: (
        "Your previous run kept re-reading files whose current content was "
        "already in `## Current file views`. Do not call read_file on those "
        "files again: make the required edits with write_whole_file.\n\n"
    ),
    OVERFLOW_NOTE: (
        "Your previous run requested far more tool calls in one response "
        "than a turn allows, which is a repetition loop. Call one tool at a "
        "time and make the required edits.\n\n"
    ),
    INVESTIGATION_NOTE: (
        "Your previous run reached the investigation call limit without "
        "making a content-changing edit. Make the required edit directly, "
        "or call `report_roadblock` if something outside your files blocks "
        "you.\n\n"
    ),
    OUTPUT_TRUNCATED_NOTE: (
        "Your previous run hit the output token limit before calling a tool "
        "or completing. Keep reasoning concise and call the required tool "
        "directly.\n\n"
    ),
    DEADLINE_NOTE: (
        "Your previous run reached the agent run time limit. Make the "
        "required edit directly without extended exploration.\n\n"
    ),
}
ROADBLOCK_RECOVERY = {
    "environment": RecoveryKind.ENVIRONMENT_ROADBLOCK,
    "plan": RecoveryKind.PLAN_ROADBLOCK,
}


def exhaustion_note(state: TDDTaskState) -> str:
    """Retry guidance for a run that stopped before finishing.

    The runner appends a specific cause to the summary when it can name one
    (a read loop, a degenerate turn); that cause is what the agent must fix,
    so it takes precedence over the generic limit message.
    """
    if state.last_outcome is not RunOutcome.EXHAUSTED:
        return ""
    for cause, note in EXHAUSTED_CAUSE_NOTES.items():
        if cause in state.summary:
            return note
    return EXHAUSTED_NOTE


def builder_policy(state: TDDTaskState) -> AccessPolicy:
    return AccessPolicy.for_task("builder", state.task)


def syntax_problems(
    rt: Runtime, worktree: Path, changed: list[str]
) -> list[str]:
    """Changed source files that no longer parse."""
    problems: list[str] = []
    for rel in changed:
        path = resolve_in_root(worktree, rel, write=True)
        if not rt.driver.handles(rel) or not path.is_file():
            continue
        try:
            rt.driver.check_syntax(path.read_text(encoding="utf-8"), rel)
        except ASTParseError as exc:
            problems.append(f"{rel} does not parse: {exc.message}")
    return problems


def _blocked(reason: str) -> dict[str, Any]:
    return {
        "route": HUMAN_BLOCKER_GATE,
        "status": TaskStatus.BLOCKED,
        "blocker_reason": reason,
    }


def pause_update(
    guarded: GuardedResult, node: TaskVerifyNode
) -> dict[str, Any] | None:
    pause = guarded.pause()
    if pause is None:
        return None
    kind, reason = pause
    return {
        "latest_test_result": guarded.result,
        "recovery": TaskRecovery(kind=kind, resume_node=node),
        **_blocked(reason),
    }


def dependency_pause(state: TDDTaskState, reason: str) -> dict[str, Any]:
    return {
        "recovery": TaskRecovery(
            kind=RecoveryKind.DEPENDENCY_MERGE,
            resume_node="prepare_dependencies",
        ),
        **_blocked(reason),
    }


def operation_id(state: TDDTaskState, node: str) -> str:
    """Stable across replays of the same node: the counter is checkpointed."""
    prefix = f"{state.session_id}:{state.task.task_id}"
    operation = f"{prefix}:{node}:{state.agent_runs}"
    if node == "review_task":
        return f"{operation}:{state.build_commit}"
    return operation


def candidate_is_current(state: TDDTaskState) -> bool:
    worktree = Path(state.worktree_path)
    head = git.head_commit(worktree)
    return head == state.build_commit and not git.changed_paths(worktree)


def build_task_graph(
    rt: Runtime, checkpointer: BaseCheckpointSaver | None
) -> CompiledStateGraph:
    limits = rt.limits
    runner = rt.test_runner()

    def scratchpad_of(state: TDDTaskState) -> Scratchpad:
        return Scratchpad(
            rt.paths.task_scratchpad(state.session_id, state.task.task_id)
        )

    def check_pause(
        state: TDDTaskState, guarded: GuardedResult, node: TaskVerifyNode
    ) -> dict[str, Any] | None:
        paused = pause_update(guarded, node)
        if paused is not None:
            recovery = paused["recovery"]
            if recovery.kind is RecoveryKind.INFRA:
                rt.halts.halt(
                    state.session_id,
                    paused["blocker_reason"],
                    state.task.task_id,
                )
        else:
            rt.halts.clear(state.session_id, state.task.task_id)
        return paused

    def hook(state: TDDTaskState, source: str) -> AuditHook:
        return agent_audit_hook(
            rt.audit(state.session_id),
            source,
            operation_id(state, source),
            state.task.task_id,
        )

    def after_dependencies(state: TDDTaskState) -> str:
        return "carry_over" if state.carry_commit else "tdd_build"

    def prepare_dependencies(state: TDDTaskState) -> dict[str, Any]:
        """Merge completed dependency branches before any task agent runs."""
        worktree = Path(state.worktree_path)
        if not state.dependency_commits:
            return {
                "start_commit": git.head_commit(worktree),
                "route": after_dependencies(state),
            }
        if git.merge_in_progress(worktree):
            return dependency_pause(
                state,
                "A dependency merge is still in progress. Resolve it in the "
                "task worktree, commit the resolution, then resume.",
            )
        dirty = git.changed_paths(worktree)
        if dirty:
            return dependency_pause(
                state,
                "Dependency setup requires a clean task worktree. Commit or "
                f"restore: {', '.join(dirty)}",
            )
        merging = ""
        try:
            for merging in state.dependency_commits:
                git.merge_branch(
                    worktree,
                    merging,
                    f"merge({merging}): dependency of {state.task.task_id}",
                    owned_paths=state.task.mutates_modules,
                )
        except git.GitError as exc:
            # merge_branch aborted, so the user has to redo the merge.
            return dependency_pause(
                state,
                f"Could not merge dependency branch {merging} (the merge "
                "was aborted). In the task worktree run "
                f"`git merge {merging}`, resolve the conflict and commit "
                f"it, then resume.\n{exc}",
            )
        return {
            "start_commit": git.head_commit(worktree),
            "route": after_dependencies(state),
        }

    def carry_over(state: TDDTaskState) -> dict[str, Any]:
        """Replay a kept task's accepted files onto the revised setup.

        A re-plan keeps a finished task whose specification did not change.
        Its owned modules and tests are restored from the accepted commit,
        and the deterministic checks decide whether they still hold on the
        revised tree; a failure goes to the builder like any other.
        """
        worktree = Path(state.worktree_path)
        paths = [
            rel
            for rel in [*state.task.mutates_modules, *state.task.test_files]
            if git.file_at(worktree, state.carry_commit, rel) is not None
        ]
        if paths:
            git.run_git(worktree, "checkout", state.carry_commit, "--", *paths)
        rt.audit(state.session_id).task(
            state.task.task_id,
            "carry_over",
            commit=state.carry_commit,
            files=paths,
        )
        return {"route": "verify_task"}

    def broken_interface(state: TDDTaskState, node: str) -> list[str]:
        if not state.start_commit:
            return []
        violations = interface_violations(
            rt.driver,
            Path(state.worktree_path),
            state.task.mutates_modules,
            state.contracts,
            state.start_commit,
        )
        if violations:
            rt.audit(state.session_id).task(
                state.task.task_id,
                "contract_violation",
                node=node,
                violations=violations,
            )
        return violations

    def case_coverage(state: TDDTaskState) -> list[str]:
        """Why the tests on disk do not implement the approved test plan."""
        if state.test_plan is None:
            return []
        try:
            return coverage_errors(
                rt.driver,
                test_sources(state),
                state.test_plan,
                baseline_test_sources(state),
            )
        except ASTParseError as exc:
            return [f"{exc.filepath} does not parse: {exc.message}"]

    def run_tests_tool(
        state: TDDTaskState,
    ) -> Callable[[list[str] | None], str]:
        """The builder's `run_tests`: the task's tests, never anything else."""
        worktree = Path(state.worktree_path)

        def run(files: list[str] | None) -> str:
            chosen = list(files) if files else list(state.task.test_files)
            foreign = [f for f in chosen if f not in state.task.test_files]
            if foreign:
                raise ValueError(
                    "run_tests only runs this task's test files "
                    f"({', '.join(state.task.test_files)}); not "
                    f"{', '.join(foreign)}"
                )
            guarded = run_guarded(
                runner,
                worktree,
                rt.driver.test_targets(chosen, worktree),
                hook(state, "tdd_build"),
            )
            pause = guarded.pause()
            if pause is not None:
                kind, reason = pause
                # Persist before unwinding the SDK. Even a crash while aborting
                # the provider must replay the pause, not the mutating agent.
                operations.record(
                    worktree,
                    operation_id(state, "tdd_build") + ":test_pause",
                    {
                        "kind": kind.value,
                        "reason": reason,
                        "files": chosen,
                        "result": guarded.result.model_dump(mode="json"),
                    },
                )
                if kind is RecoveryKind.INFRA:
                    rt.halts.halt(state.session_id, reason, state.task.task_id)
                raise BuilderTestPaused(reason)
            return describe_test_run(guarded.result)

        return run

    def run_agent(
        state: TDDTaskState,
        node: TaskAgentNode,
        invoke: Callable[[], AgentRun],
        route: str,
    ) -> dict[str, Any]:
        """Run the builder once per operation; replays reuse its result."""
        halted = rt.halts.reason(state.session_id)
        if halted is not None:
            rt.audit(state.session_id).task(
                state.task.task_id, "task_halted", node=node, reason=halted
            )
            recovery = TaskRecovery(kind=RecoveryKind.HALTED, resume_node=node)
            return {
                "recovery": recovery,
                **_blocked(
                    "Stopped before calling the agent: another task could "
                    f"not run tests.\n{halted}"
                ),
            }
        notes = scratchpad_of(state)

        def serialize(r: AgentRun) -> dict[str, Any]:
            report = notes.roadblock()
            return {
                "summary": r.summary,
                "outcome": r.outcome.value,
                "stop_cause": r.stop_cause.value,
                "roadblock": (
                    report.model_dump(mode="json")
                    if report is not None
                    else None
                ),
            }

        def start() -> AgentRun:
            # A report from an earlier run is not this run's: the builder
            # decides again, with the scratchpad's history in front of it.
            notes.clear_roadblock()
            try:
                return invoke()
            except BuilderTestPaused as exc:
                return AgentRun(summary=str(exc))

        try:
            _run, done = operations.run_once(
                Path(state.worktree_path),
                operation_id(state, node),
                start,
                serialize,
                audit=hook(state, node),
            )
        except operations.UncertainOperation as exc:
            recovery = TaskRecovery(
                kind=RecoveryKind.UNCERTAIN_OPERATION,
                resume_node=node,
                operation=exc.operation,
                attempt=exc.attempt,
            )
            return {"recovery": recovery, **_blocked(str(exc))}
        except ProviderRequestError as exc:
            recovery = TaskRecovery(
                kind=RecoveryKind.PROVIDER_REJECTED, resume_node=node
            )
            reason = f"{exc}. The agent made no edits; retry runs it again."
            return {"recovery": recovery, **_blocked(reason)}
        raw_roadblock = done["roadblock"]
        return {
            "agent_runs": state.agent_runs + 1,
            "summary": done["summary"],
            "last_outcome": RunOutcome(done["outcome"]),
            "last_stop_cause": AgentStopCause(done["stop_cause"]),
            "roadblock": (
                Roadblock.model_validate(raw_roadblock)
                if raw_roadblock
                else None
            ),
            "route": route,
        }

    def tdd_build(state: TDDTaskState) -> dict[str, Any]:
        worktree = Path(state.worktree_path)
        pause_key = operation_id(state, "tdd_build") + ":test_pause"
        saved = operations.completed(worktree, pause_key)
        update: dict[str, Any] = {}
        if saved is None:
            update = invoke_builder(state)
            saved = operations.completed(worktree, pause_key)
        if saved is None:
            return update
        kind = RecoveryKind(saved["kind"])
        if kind is RecoveryKind.INFRA:
            rt.halts.halt(state.session_id, saved["reason"], state.task.task_id)
        return {
            "agent_runs": state.agent_runs + 1,
            "latest_test_result": TestResult.model_validate(saved["result"]),
            "paused_test_files": saved["files"],
            "recovery": TaskRecovery(
                kind=kind, resume_node="resume_builder_tests"
            ),
            **_blocked(saved["reason"]),
        }

    def resume_builder_tests(state: TDDTaskState) -> dict[str, Any]:
        worktree = Path(state.worktree_path)
        guarded = run_guarded(
            runner,
            worktree,
            rt.driver.test_targets(state.paused_test_files, worktree),
            hook(state, "resume_builder_tests"),
        )
        paused = check_pause(state, guarded, "resume_builder_tests")
        if paused is not None:
            return paused
        # A red result is useful feedback during a build. Only verify_task
        # decides whether the finished candidate passes.
        return {
            "latest_test_result": guarded.result,
            "paused_test_files": [],
            "feedback": f"{state.feedback}\n\nResumed test run:\n"
            + describe_test_run(guarded.result),
            "route": "tdd_build",
        }

    def invoke_builder(state: TDDTaskState) -> dict[str, Any]:
        notes = scratchpad_of(state)
        config = rt.tool_config(
            state.worktree_path,
            builder_policy(state),
            extra={
                SCRATCHPAD_KEY: str(notes.path),
                RUN_TESTS_KEY: run_tests_tool(state),
            },
        )
        update = run_agent(
            state,
            "tdd_build",
            lambda: rt.suite.builder(
                state.task,
                state.contracts,
                state.test_plan,
                state.feedback,
                config,
                hook(state, "tdd_build"),
            ),
            "verify_task",
        )
        roadblock: Roadblock | None = update.get("roadblock")
        if roadblock is None:
            return update
        # The builder stopped on purpose: verifying a half-built task would
        # only turn its report into a pile of failing checks.
        rt.audit(state.session_id).task(
            state.task.task_id,
            "roadblock",
            kind=roadblock.kind,
            details=roadblock.details,
            attempts=roadblock.attempts,
        )
        return {
            **update,
            "recovery": TaskRecovery(
                kind=ROADBLOCK_RECOVERY[roadblock.kind],
                resume_node="tdd_build",
            ),
            **_blocked(
                f"The builder reported a {roadblock.kind} roadblock: "
                f"{roadblock.details}"
                + (
                    f"\nTried: {roadblock.attempts}"
                    if roadblock.attempts
                    else ""
                )
                + "\n\nResolve the blocker and `resume`, or `retry` with "
                "guidance. If a tracked file outside the task must change: "
                + UNOWNED_FILE_TIP
            ),
        }

    def send_back(
        state: TDDTaskState,
        feedback: str,
        reason: str,
        *,
        after_build: bool = True,
    ) -> dict[str, Any]:
        """Return the task to the builder, or block once retries are spent.

        `after_build` is false for a review rejection: the builder's last run
        finished, so its exhaustion note no longer applies.
        """
        retries = state.build_retries
        guidance = (exhaustion_note(state) if after_build else "") + feedback
        if retries >= limits.max_build_retries:
            return {
                "feedback": guidance,
                **_blocked(
                    f"The task was sent back to the builder {retries} times "
                    f"and still fails verification ({reason}).\n\n{feedback}"
                ),
            }
        return {
            "feedback": guidance,
            "build_retries": retries + 1,
            "route": "tdd_build",
        }

    def verify_task(state: TDDTaskState) -> dict[str, Any]:
        worktree = Path(state.worktree_path)
        if not state.start_commit:
            return _blocked(
                "Cannot verify the task: its start commit is unknown."
            )
        if not git.is_ancestor(worktree, state.start_commit):
            return _blocked(
                "The task no longer descends from its start commit."
            )
        policy = builder_policy(state)
        changed = git.changed_paths(worktree)
        tree = git.candidate_tree(worktree)
        candidate_paths = git.changed_files(worktree, state.start_commit, tree)
        unexpected = policy.unexpected(set(changed) | set(candidate_paths))
        if unexpected:
            return _blocked(
                "Changes outside the files this task owns: "
                f"{', '.join(unexpected)}. Revert them and resume, unless "
                "the task needs them changed. " + UNOWNED_FILE_TIP
            )
        try:
            for rel in state.task.test_files:
                path = resolve_in_root(worktree, rel, write=True)
                if not path.is_file():
                    return send_back(
                        state, f"Missing declared test file: {rel}", "tests"
                    )
                if git.file_at(worktree, tree, rel) != path.read_text(
                    encoding="utf-8"
                ):
                    return _blocked(
                        f"Declared test {rel} is missing from the Git "
                        "candidate or differs from its working copy. "
                        "Check ignore rules "
                        "and Git filters before resuming."
                    )
            problems = syntax_problems(rt, worktree, candidate_paths)
        except PathSecurityError as exc:
            return _blocked(str(exc))
        if problems:
            return send_back(
                state,
                "Files that no longer parse:\n"
                + "\n".join(f"- {p}" for p in problems),
                "syntax",
            )
        violations = broken_interface(state, "verify_task")
        if violations:
            bullets = "\n".join(f"- {v}" for v in violations)
            return send_back(
                state,
                "The change broke the module interface; restore these "
                f"declarations (only bodies may change):\n{bullets}",
                "interface",
            )
        coverage = case_coverage(state)
        if coverage:
            return send_back(
                state,
                "The tests do not match the approved test plan: "
                + "; ".join(coverage),
                "case coverage",
            )
        guarded = run_guarded(
            runner,
            worktree,
            rt.driver.test_targets(state.task.test_files, worktree),
            hook(state, "verify_task"),
        )
        result = guarded.result
        paused = check_pause(state, guarded, "verify_task")
        if paused is not None:
            return paused
        if result.outcome is not TestOutcome.PASSED:
            return send_back(
                state,
                describe_test_run(result),
                f"tests {result.outcome.value}",
            )
        try:
            control = run_stub_control(
                rt, state, runner, hook(state, "verify_task")
            )
        except PathSecurityError as exc:
            return _blocked(str(exc))
        paused = check_pause(state, control.guarded, "verify_task")
        if paused is not None:
            return paused
        if state.test_plan is not None:
            untagged = untagged_tests(rt.driver, test_sources(state))
            if untagged:
                rt.audit(state.session_id).task(
                    state.task.task_id, "untagged_tests", tests=untagged
                )
        sha = git.commit_all(
            worktree,
            git.with_operation(
                f"feat({state.task.task_id}): tdd build",
                operation_id(state, "verify_task"),
            ),
            paths=changed,
        ) or git.head_commit(worktree)
        if (
            git.run_git(worktree, "rev-parse", f"{sha}^{{tree}}").strip()
            != tree
        ):
            return _blocked(
                "The task changed during verification. Inspect it and resume."
            )
        return {
            "latest_test_result": result,
            "control_evidence": control.evidence,
            "build_commit": sha,
            "route": "review_task",
        }

    def review_stalled(reason: str, brief: str) -> dict[str, Any]:
        return {
            "recovery": TaskRecovery(
                kind=RecoveryKind.REVIEW_EXHAUSTED, resume_node="review_task"
            ),
            **_blocked(
                f"{reason} Read the evidence: `resume` accepts the work as "
                "it is, `retry` sends it back to the builder with your "
                f"guidance.\n\n{brief}"
            ),
        }

    def review_task(state: TDDTaskState) -> dict[str, Any]:
        """Independent read-only review; always runs before a task is done."""
        node: TaskAgentNode = "review_task"
        if not candidate_is_current(state):
            return {"route": "verify_task"}
        if state.carry_commit and state.agent_runs == 0:
            # No agent ran: the files are the accepted commit's, already
            # reviewed against the same specification and test plan, and
            # verify_task has just re-checked them on the revised tree.
            rt.audit(state.session_id).task(
                state.task.task_id,
                "review_carried",
                commit=state.carry_commit,
                build_commit=state.build_commit,
            )
            return {"route": "finalize"}
        allowance = rt.config.recovery.max_reviews
        brief = review_brief(rt, state)
        if state.reviews_used >= allowance:
            return {
                **review_stalled(
                    "The task review allowance is exhausted.", brief
                ),
            }
        halted = rt.halts.reason(state.session_id)
        if halted is not None:
            return {
                "recovery": TaskRecovery(
                    kind=RecoveryKind.HALTED, resume_node=node
                ),
                **_blocked(
                    "Stopped before calling the agent: another task could "
                    f"not run tests.\n{halted}"
                ),
            }
        try:
            _run, done = operations.run_once(
                Path(state.worktree_path),
                operation_id(state, node),
                lambda: rt.suite.task_review(
                    state.task,
                    state.test_plan,
                    brief,
                    rt.tool_config(
                        state.worktree_path,
                        AccessPolicy.read_only("task_review"),
                    ),
                    hook(state, node),
                ),
                lambda r: {
                    "verdict": (
                        r.output.model_dump(mode="json")
                        if r.output is not None
                        else None
                    )
                },
                read_only=True,
                audit=hook(state, node),
            )
        except ProviderRequestError as exc:
            return {
                "recovery": TaskRecovery(
                    kind=RecoveryKind.PROVIDER_REJECTED, resume_node=node
                ),
                **_blocked(f"{exc}. Nothing was changed; retry runs it again."),
            }
        except (StructuredOutputError, RuntimeError, TimeoutError) as exc:
            return {
                "agent_runs": state.agent_runs + 1,
                "reviews_used": state.reviews_used + 1,
                **review_stalled(
                    f"The task review could not complete: {exc}.", brief
                ),
            }
        raw = done.get("verdict")
        verdict = TaskReviewVerdict.model_validate(raw) if raw else None
        update: dict[str, Any] = {
            "agent_runs": state.agent_runs + 1,
            "reviews_used": state.reviews_used + 1,
            "review": verdict,
        }
        if verdict is None:
            return {
                **update,
                **review_stalled("The task review returned no verdict.", brief),
            }
        if verdict.approved:
            return {
                **update,
                "route": "finalize"
                if candidate_is_current(state)
                else "verify_task",
            }
        reasons = "\n".join(f"- {r}" for r in verdict.reasons)
        rt.audit(state.session_id).task(
            state.task.task_id,
            "review_rejected",
            summary=verdict.summary,
            reasons=verdict.reasons,
        )
        sent_back = send_back(
            state,
            "An independent review rejected the work: "
            f"{verdict.summary}\n{reasons}".strip(),
            "review",
            after_build=False,
        )
        return {**update, **sent_back}

    def note_resolution(state: TDDTaskState, text: str) -> None:
        """Tell the next builder run a roadblock was dealt with."""
        notes = scratchpad_of(state)
        with contextlib.suppress(ScratchpadError):
            notes.update(ROADBLOCKS, "")
            notes.update(
                DECISIONS, f"- Roadblock resolved: {text}", append=True
            )

    def human_blocker_gate(state: TDDTaskState) -> dict[str, Any]:
        decision = state.human_decision
        cleared: dict[str, Any] = {
            "human_decision": None,
            "blocker_reason": "",
            "status": TaskStatus.RUNNING,
            "recovery": None,
            "roadblock": None,
            # A human decision starts a fresh attempt: spent budgets reset.
            "build_retries": 0,
            "reviews_used": 0,
        }
        stay = {"human_decision": None, "route": HUMAN_BLOCKER_GATE}
        if decision is None:
            return {"route": HUMAN_BLOCKER_GATE}
        rt.audit(state.session_id).task(
            state.task.task_id,
            "human_decision",
            gate=HUMAN_BLOCKER_GATE,
            action=decision.action,
            feedback=decision.feedback,
            reason=state.blocker_reason,
            recovery=state.recovery,
        )
        if decision.action == "abort":
            return {
                **cleared,
                "status": TaskStatus.FAILED,
                "route": END,
                "summary": f"Aborted: {decision.feedback}",
            }
        guidance = (
            f"Human guidance: {decision.feedback}\n\n{state.feedback}"
            if decision.feedback
            else state.feedback
        )
        recovery = state.recovery
        if recovery is not None:
            if recovery.resume_node == "resume_builder_tests":
                if (
                    recovery.kind is RecoveryKind.INFRA
                    and decision.action != "resume"
                ):
                    return stay
                # Guidance on a mutation retry must not bypass the recheck.
                return {
                    **cleared,
                    "feedback": guidance,
                    "route": "resume_builder_tests",
                }
            if recovery.kind is RecoveryKind.DEPENDENCY_MERGE:
                if decision.action != "resume":
                    return stay
                return {**cleared, "route": recovery.resume_node}
            if recovery.kind is RecoveryKind.UNCERTAIN_OPERATION:
                if decision.action != "retry":
                    return stay
                operations.authorize_retry(
                    Path(state.worktree_path),
                    recovery.operation,
                    recovery.attempt,
                )
                return {
                    **cleared,
                    "feedback": guidance,
                    "route": recovery.resume_node,
                }
            if recovery.kind is RecoveryKind.PROVIDER_REJECTED:
                # Nothing was edited, so only a fresh agent call can help.
                if decision.action != "retry":
                    return stay
                return {
                    **cleared,
                    "feedback": guidance,
                    "route": recovery.resume_node,
                }
            if recovery.kind is RecoveryKind.REVIEW_EXHAUSTED:
                if decision.action == "resume":
                    return {
                        **cleared,
                        "route": "finalize"
                        if candidate_is_current(state)
                        else "verify_task",
                    }
                return {**cleared, "feedback": guidance, "route": "tdd_build"}
            if recovery.kind in ROADBLOCK_RECOVERY.values():
                # The builder stopped early, so both answers mean "build
                # again"; a human fix and a human instruction read the same.
                note_resolution(
                    state,
                    decision.feedback or "fixed in the worktree by a human",
                )
                return {
                    **cleared,
                    "feedback": guidance,
                    "route": "tdd_build",
                }
            if decision.action == "resume":
                # Re-verify the same candidate; retry budgets are spent anew.
                return {**cleared, "route": recovery.resume_node}
            if recovery.kind in (RecoveryKind.INFRA, RecoveryKind.HALTED):
                # An agent cannot repair the environment.
                return stay
        if decision.action == "retry":
            return {**cleared, "feedback": guidance, "route": "tdd_build"}
        # "resume": the human fixed the worktree; verify before moving on.
        return {**cleared, "route": "verify_task"}

    def finalize(state: TDDTaskState) -> dict[str, Any]:
        return {"status": TaskStatus.COMPLETED, "route": END}

    graph = StateGraph(TDDTaskState)
    nodes = {
        "prepare_dependencies": (
            prepare_dependencies,
            Activity("🔗", "Merging dependency branches"),
        ),
        "carry_over": (
            carry_over,
            Activity("♻️", "Replaying a task kept by the re-plan"),
        ),
        "tdd_build": (
            tdd_build,
            Activity("🛠️", "Building task (tests, code, refactor)"),
        ),
        "verify_task": (
            verify_task,
            Activity("🧪", "Verifying task"),
        ),
        "resume_builder_tests": (
            resume_builder_tests,
            Activity("🧪", "Re-running the builder's paused tests"),
        ),
        "review_task": (
            review_task,
            Activity("🔎", "Reviewing task"),
        ),
        HUMAN_BLOCKER_GATE: (
            human_blocker_gate,
            Activity("🚦", "Applying human decision"),
        ),
        "finalize": (
            finalize,
            Activity("🏁", "Completing task"),
        ),
    }
    for name, (fn, activity) in nodes.items():
        graph.add_node(name, logged_task_node(rt, name, fn, activity))

    def by_route(state: TDDTaskState) -> str:
        return state.route

    graph.add_edge(START, "prepare_dependencies")
    graph.add_conditional_edges(
        "prepare_dependencies",
        by_route,
        ["tdd_build", "carry_over", HUMAN_BLOCKER_GATE],
    )
    graph.add_conditional_edges("carry_over", by_route, ["verify_task"])
    graph.add_conditional_edges(
        "tdd_build", by_route, ["verify_task", HUMAN_BLOCKER_GATE]
    )
    graph.add_conditional_edges(
        "resume_builder_tests", by_route, ["tdd_build", HUMAN_BLOCKER_GATE]
    )
    graph.add_conditional_edges(
        "verify_task",
        by_route,
        ["review_task", "tdd_build", HUMAN_BLOCKER_GATE],
    )
    graph.add_conditional_edges(
        "review_task",
        by_route,
        ["finalize", "verify_task", "tdd_build", HUMAN_BLOCKER_GATE],
    )
    graph.add_conditional_edges(
        HUMAN_BLOCKER_GATE,
        by_route,
        [
            "prepare_dependencies",
            "tdd_build",
            "resume_builder_tests",
            "verify_task",
            "review_task",
            "finalize",
            HUMAN_BLOCKER_GATE,
            END,
        ],
    )
    graph.add_edge("finalize", END)
    return graph.compile(
        checkpointer=checkpointer, interrupt_before=[HUMAN_BLOCKER_GATE]
    )
