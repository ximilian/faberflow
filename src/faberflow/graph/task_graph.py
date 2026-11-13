"""Per-task TDD subgraph: PhaseRed -> PhaseGreen -> PhaseRefactor."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel

from faberflow import git, operations
from faberflow.agents import (
    DEADLINE_NOTE,
    INVESTIGATION_NOTE,
    OUTPUT_TRUNCATED_NOTE,
    AgentRun,
)
from faberflow.agents.runner import OVERFLOW_NOTE, STALLED_NOTE
from faberflow.audit import Activity, AuditHook
from faberflow.config import TestDefectMode
from faberflow.contracts import interface_violations
from faberflow.drivers import ASTParseError
from faberflow.graph.runtime import Runtime, agent_audit_hook, logged_task_node
from faberflow.graph.task_recovery import (
    approved_repair_files,
    bounded_test_runner,
    build_candidate_review_brief,
    build_failure_evidence_brief,
    can_attempt_test_repair,
    can_review_failure,
    cleanup_recovery_worktree,
    compute_incident_id,
    copy_owned_modules,
    format_diagnosis_blocker,
    prepare_recovery_worktree,
    recovery_worktree_path,
    restore_baseline_modules,
    test_files_digest,
    tree_snapshot_digest,
    validate_candidate_tests,
)
from faberflow.harness import (
    GuardedResult,
    RedVerdict,
    evaluate_red,
    failure_signature,
    foreign_stubs,
    run_guarded,
)
from faberflow.policy import AccessPolicy
from faberflow.provider_errors import ProviderRequestError
from faberflow.state import (
    AgentExecutionSummary,
    AgentStopCause,
    CandidateReviewVerdict,
    FailureCategory,
    FailureDiagnosis,
    RecoveryKind,
    RunOutcome,
    SyntaxIssue,
    TaskAgentNode,
    TaskRecovery,
    TaskStatus,
    TaskVerifyNode,
    TDDPhase,
    TDDTaskState,
    TechnicalTask,
    TestDefect,
    TestOutcome,
    TestResult,
)
from faberflow.tools import _atomic_write

HUMAN_BLOCKER_GATE = "human_blocker_gate"
MAX_CACHED_FILE_CHARS = 20_000
AGENT_FOR: dict[str, TaskAgentNode] = {
    "verify_red": "phase_red",
    "verify_green": "phase_green",
    "verify_refactor": "phase_refactor",
    "verify_repaired_red": "repair_tests",
    "verify_repaired_green": "repair_tests",
}
# Fed back after a run that hit `llm.max_tool_iterations` and still failed.
EXHAUSTED_NOTE = (
    "Your previous attempt stopped at the tool-call limit before finishing. "
    "Make the required edits early instead of re-reading files.\n\n"
)
# The runner stops early when it can name the cause; the retry must say which,
# because "hit the limit" and "looped on files you already had" need different
# corrections from the agent.
EXHAUSTED_CAUSE_NOTES = {
    STALLED_NOTE: (
        "Your previous attempt kept re-reading files whose current content "
        "was already in `## Current file views`. Do not call read_file on "
        "those files again: make the required edits with write_whole_file.\n\n"
    ),
    OVERFLOW_NOTE: (
        "Your previous attempt requested far more tool calls in one response "
        "than a turn allows, which is a repetition loop. Call one tool at a "
        "time and make the required edits.\n\n"
    ),
    INVESTIGATION_NOTE: (
        "Your previous attempt reached the investigation call limit without "
        "making a content-changing edit. Make the required edit directly or "
        "call `report_test_defect` if a test contradicts the acceptance "
        "criteria.\n\n"
    ),
    OUTPUT_TRUNCATED_NOTE: (
        "Your previous attempt hit the output token limit before calling a "
        "tool or completing. Keep reasoning concise and call the required "
        "tool directly.\n\n"
    ),
    DEADLINE_NOTE: (
        "Your previous attempt reached the agent run time limit. Make the "
        "required edit directly without extended exploration.\n\n"
    ),
}
NO_GREEN_EDITS_NOTE = (
    "Your previous attempt made no changes to the owned modules. "
    "Modify the owned modules directly with write_whole_file or the AST "
    "tools.\n\n"
)
# Two consecutive no-edit attempts mean the agent cannot satisfy the tests by
# editing what it owns; a human has to look at the tests themselves.
MAX_NO_EDIT_ATTEMPTS = 2
# Identical failures despite edits: matches doctor.REPEATED_FAILURES, so the
# in-loop guard and the post-hoc report agree on what "stuck" means.
MAX_REPEATED_FAILURES = 3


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


def find_syntax_issue(rt: Runtime, worktree: Path) -> SyntaxIssue | None:
    for rel in git.changed_files(worktree):
        path = worktree / rel
        if not rt.driver.handles(rel) or not path.is_file():
            continue
        try:
            rt.driver.check_syntax(path.read_text(encoding="utf-8"), rel)
        except ASTParseError as exc:
            return SyntaxIssue(filepath=rel, message=exc.message)
    return None


def revert_unexpected(worktree: Path, policy: AccessPolicy) -> list[str]:
    """Restore every changed path the phase's policy does not allow."""
    changed = git.changed_paths(worktree)
    unexpected = policy.unexpected(changed)
    if not unexpected:
        return []
    in_head = set(
        git.run_git(
            worktree, "ls-tree", "-r", "-z", "--name-only", "HEAD"
        ).split("\0")
    )
    for rel in unexpected:
        if rel in in_head:
            git.run_git(worktree, "checkout", "HEAD", "--", rel)
        else:
            git.run_git(
                worktree, "rm", "-q", "--cached", "--ignore-unmatch", "--", rel
            )
            (worktree / rel).unlink(missing_ok=True)
    return unexpected


def foreign_stub_reason(state: TDDTaskState, foreign: list[str]) -> str:
    owned = ", ".join(state.task.mutates_modules)
    return (
        f"Tests reach not-implemented stubs of {', '.join(foreign)}, which "
        f"this task does not own, so no change to {owned} can make them "
        "pass. Test only the behaviour of the owned modules; for symbols of "
        "other modules assert only that they are importable or re-exported, "
        "or mock them. If the task truly needs their behaviour, the plan is "
        "missing a `depends_on` on the task that owns them."
    )


def red_policy(task: TechnicalTask) -> AccessPolicy:
    return AccessPolicy.for_paths("phase_red", task.test_files)


def green_policy(task: TechnicalTask, role: str) -> AccessPolicy:
    return AccessPolicy.for_paths(role, task.mutates_modules)


def cache_test_files(worktree: Path, test_files: list[str]) -> dict[str, str]:
    """Read the red-phase tests for PhaseGreen, marking any capped file.

    The marker matters: a silently truncated test file leaves the agent
    unable to see the assertion it is asked to satisfy.
    """
    cache: dict[str, str] = {}
    for rel in test_files:
        path = worktree / rel
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        if len(text) > MAX_CACHED_FILE_CHARS:
            text = (
                text[:MAX_CACHED_FILE_CHARS]
                + f"\n[... {rel} truncated by faberflow at "
                f"{MAX_CACHED_FILE_CHARS} characters; read the rest with "
                "read_file ...]"
            )
        cache[rel] = text
    return cache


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
    return f"{state.session_id}:{state.task.task_id}:{node}:{state.agent_runs}"


def build_task_graph(
    rt: Runtime, checkpointer: BaseCheckpointSaver | None
) -> CompiledStateGraph:
    limits = rt.limits
    runner = rt.test_runner()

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

    def prepare_dependencies(state: TDDTaskState) -> dict[str, Any]:
        """Merge completed dependency branches before any task agent runs."""
        worktree = Path(state.worktree_path)
        if not state.dependency_branches:
            return {
                "start_commit": git.head_commit(worktree),
                "route": "phase_red",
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
            for merging in state.dependency_branches:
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
        return {"start_commit": git.head_commit(worktree), "route": "phase_red"}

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

    def run_agent(
        state: TDDTaskState,
        node: TaskAgentNode,
        invoke: Callable[[], AgentRun],
        route: TaskVerifyNode,
    ) -> dict[str, Any]:
        """Run the phase agent once per operation; replays reuse its result."""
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
        try:
            _run, done = operations.run_once(
                Path(state.worktree_path),
                operation_id(state, node),
                invoke,
                lambda r: {
                    "summary": r.summary,
                    "outcome": r.outcome.value,
                    "stop_cause": getattr(
                        r, "stop_cause", AgentStopCause.COMPLETED
                    ).value,
                    "execution": (
                        r.execution.model_dump(mode="json")
                        if getattr(r, "execution", None) is not None
                        else None
                    ),
                    "files_edited": r.files_edited,
                    "test_defect": (
                        r.test_defect.model_dump(mode="json")
                        if r.test_defect is not None
                        else None
                    ),
                },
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
        defect = done.get("test_defect")
        raw_exec = done.get("execution")
        raw_cause = done.get("stop_cause")
        outcome = RunOutcome(done["outcome"])
        stop_cause = (
            AgentStopCause(raw_cause)
            if raw_cause
            else (
                AgentStopCause.MAX_ITERATIONS
                if outcome is RunOutcome.EXHAUSTED
                else AgentStopCause.COMPLETED
            )
        )
        return {
            "agent_runs": state.agent_runs + 1,
            "summary": done["summary"],
            "last_outcome": outcome,
            "last_stop_cause": stop_cause,
            "last_execution": (
                AgentExecutionSummary.model_validate(raw_exec)
                if raw_exec
                else None
            ),
            "last_files_edited": list(done.get("files_edited") or []),
            "test_defect": (
                TestDefect.model_validate(defect) if defect else None
            ),
            "route": route,
        }

    def phase_red(state: TDDTaskState) -> dict[str, Any]:
        update = run_agent(
            state,
            "phase_red",
            lambda: rt.suite.phase_red(
                state.task,
                state.contracts,
                state.feedback,
                rt.tool_config(state.worktree_path, red_policy(state.task)),
                hook(state, "phase_red"),
            ),
            "verify_red",
        )
        return {**update, "phase": TDDPhase.RED}

    def verify_red(state: TDDTaskState) -> dict[str, Any]:
        worktree = Path(state.worktree_path)
        reverted = revert_unexpected(worktree, red_policy(state.task))
        changed = git.changed_paths(worktree)
        prefix = exhaustion_note(state) + (
            f"PhaseRed may only write its declared test files "
            f"(reverted: {', '.join(reverted)}). "
            if reverted
            else ""
        )
        # The agent may stop (e.g. at the tool-call limit) without writing its
        # tests: reject that before spawning the test command, which would
        # report a misleading collection error on missing test files.
        missing = [
            rel
            for rel in state.task.test_files
            if not (worktree / rel).is_file()
        ]
        if missing or not changed:
            reason = (
                "PhaseRed did not create the declared test files "
                f"(missing: {', '.join(missing)}); "
                "call write_whole_file to write them."
                if missing
                else "PhaseRed made no changes to the declared test files "
                f"({', '.join(state.task.test_files)}); "
                "call write_whole_file to write failing tests."
            )
            retries = state.red_retries + 1
            update: dict[str, Any] = {
                "red_retries": retries,
                "feedback": f"{prefix}{reason}",
            }
            if retries >= limits.max_red_retries:
                return {
                    **update,
                    **_blocked(f"PhaseRed rejected {retries} times: {reason}"),
                }
            return {**update, "route": "phase_red"}
        guarded = run_guarded(
            runner,
            worktree,
            rt.driver.test_targets(state.task.test_files),
            hook(state, "verify_red"),
        )
        paused = check_pause(state, guarded, "verify_red")
        if paused is not None:
            return paused
        result = guarded.result
        verdict = evaluate_red(result)
        if verdict.accepted:
            foreign = foreign_stubs(
                result,
                rt.driver.test_profile,
                state.task.mutates_modules,
                [c.module_path for c in state.contracts],
            )
            if foreign:
                verdict = RedVerdict(False, foreign_stub_reason(state, foreign))
        if verdict.accepted:
            sha = git.commit_all(
                worktree,
                git.with_operation(
                    f"test({state.task.task_id}): red phase",
                    operation_id(state, "verify_red"),
                ),
                paths=changed,
            ) or git.head_commit(worktree)
            cache = cache_test_files(worktree, state.task.test_files)
            return {
                "route": "phase_green",
                "phase": TDDPhase.GREEN,
                "red_commit": sha,
                "accepted_test_digest": test_files_digest(
                    worktree, state.task.test_files
                ),
                "latest_test_result": result,
                "file_cache": cache,
                "feedback": result.output,
            }
        retries = state.red_retries + 1
        feedback = f"{prefix}{verdict.reason}\n\n{result.output}"
        update: dict[str, Any] = {
            "red_retries": retries,
            "latest_test_result": result,
            "feedback": feedback,
        }
        if retries >= limits.max_red_retries:
            return {
                **update,
                **_blocked(
                    f"PhaseRed rejected {retries} times: {verdict.reason}"
                ),
            }
        return {**update, "route": "phase_red"}

    def phase_green(state: TDDTaskState) -> dict[str, Any]:
        return run_agent(
            state,
            "phase_green",
            lambda: rt.suite.phase_green(
                state.task,
                state.contracts,
                state.file_cache,
                state.feedback,
                rt.tool_config(
                    state.worktree_path,
                    green_policy(state.task, "phase_green"),
                ),
                hook(state, "phase_green"),
            ),
            "verify_green",
        )

    def verify_green(state: TDDTaskState) -> dict[str, Any]:
        worktree = Path(state.worktree_path)
        policy = green_policy(state.task, "phase_green")
        changed = git.changed_paths(worktree)
        unexpected = policy.unexpected(changed)
        if unexpected:
            return _blocked(
                "Changes outside the task's owned modules: "
                f"{', '.join(unexpected)}. Revert them (tests are fixed "
                "after PhaseRed) and resume."
            )
        issue = find_syntax_issue(rt, worktree)
        if issue is not None:
            if state.syntax_retries >= limits.max_syntax_retries:
                return {
                    "syntax_error": issue,
                    **_blocked(
                        f"Syntax failures >= {limits.max_syntax_retries}: "
                        f"{issue.filepath}: {issue.message}"
                    ),
                }
            return {"route": "syntax_recovery", "syntax_error": issue}
        violations = broken_interface(state, "verify_green")
        if violations:
            bullets = "\n".join(f"- {v}" for v in violations)
            retries = state.green_retries + 1
            update = {
                "green_retries": retries,
                "feedback": exhaustion_note(state)
                + "The change broke the module interface; restore these "
                f"declarations (only bodies may change):\n{bullets}",
            }
            if retries >= limits.max_green_retries:
                return {
                    **update,
                    **_blocked(
                        f"Interface still broken after {retries} PhaseGreen "
                        f"attempts:\n{bullets}"
                    ),
                }
            return {**update, "route": "phase_green"}

        guarded = run_guarded(
            runner,
            worktree,
            rt.driver.test_targets(state.task.test_files),
            hook(state, "verify_green"),
        )
        result = guarded.result
        update: dict[str, Any] = {
            "latest_test_result": result,
            "syntax_error": None,
            "syntax_retries": 0,
        }
        paused = check_pause(state, guarded, "verify_green")
        if paused is not None:
            return {**update, **paused}
        if result.outcome is TestOutcome.PASSED:
            sha = git.commit_all(
                worktree,
                git.with_operation(
                    f"feat({state.task.task_id}): green phase",
                    operation_id(state, "verify_green"),
                ),
                paths=changed,
            ) or git.head_commit(worktree)
            return {
                **update,
                "route": "phase_refactor",
                "phase": TDDPhase.REFACTOR,
                "green_commit": sha,
                "no_edit_attempts": 0,
                "failure_signature": "",
                "repeated_failures": 0,
                "test_defect": None,
            }
        retries = state.green_retries + 1

        def route_to_review(
            base: dict[str, Any], reason: str
        ) -> dict[str, Any]:
            budget = state.recovery_budget.model_copy(
                update={
                    "incident_id": compute_incident_id(state, result),
                    "last_stage": "review_failure",
                    "rejection_reason": reason,
                }
            )
            return {
                **base,
                "recovery_budget": budget,
                "route": "review_failure",
            }

        # A reported defect is a diagnosis, not a failed attempt: route to
        # independent failure review (when automatic repair is enabled) or
        # block immediately with the reported defect.
        if state.test_defect is not None:
            defect = state.test_defect
            defect_reason = (
                f"PhaseGreen reports that the test is wrong: "
                f"{defect.test_id}\n"
                f"expected: {defect.expected or '(not given)'}\n"
                f"actual: {defect.actual or '(not given)'}\n"
                f"why: {defect.why or '(not given)'}\n\n"
                "Fix the test or the task's acceptance criteria, then "
                f"resume.\n{result.output}"
            )
            defect_update = {
                "green_retries": retries,
                "latest_test_result": result,
            }
            if (
                rt.config.recovery.test_defects is TestDefectMode.AUTOMATIC
                and can_review_failure(rt, state, result)
            ):
                return route_to_review(defect_update, defect_reason)
            return {**defect_update, **_blocked(defect_reason)}
        # Judge "did this attempt edit anything" from the agent run, not from
        # the worktree diff: failed attempts are never reverted, so `changed`
        # stays non-empty from the second attempt onwards.
        edited = bool(state.last_files_edited)
        no_edit_attempts = 0 if edited else state.no_edit_attempts + 1
        no_edits = "" if edited else NO_GREEN_EDITS_NOTE
        signature = failure_signature(result, rt.driver.test_profile)
        repeated_failures = (
            state.repeated_failures + 1
            if signature and signature == state.failure_signature
            else 1
        )
        update |= {
            "green_retries": retries,
            "no_edit_attempts": no_edit_attempts,
            "failure_signature": signature,
            "repeated_failures": repeated_failures,
            "feedback": exhaustion_note(state) + no_edits + result.output,
        }
        investigation_stalled = (
            state.last_stop_cause is AgentStopCause.INVESTIGATION_LIMIT
            and result.outcome is not TestOutcome.NOT_IMPLEMENTED
        )
        if no_edit_attempts >= MAX_NO_EDIT_ATTEMPTS:
            # Two very different failures look identical from the outside:
            # the agent never reached the writing step (it burned its tool
            # budget exploring, so the stubs are still untouched), or it
            # edited and the tests still fail. Neither proves the tests are
            # defective without an independent review.
            if result.outcome is TestOutcome.NOT_IMPLEMENTED:
                reason = (
                    f"PhaseGreen edited nothing in {no_edit_attempts} "
                    "consecutive attempts and the tests still fail on the "
                    "untouched stubs (NotImplementedError), so the agent "
                    "never reached the writing step. This is an exploration "
                    "or tooling failure, not a test/implementation "
                    "disagreement: check the task log for repeated "
                    "fruitless searches or reads, raise "
                    "llm.max_tool_iterations, or implement the owned modules "
                    "yourself and resume."
                )
                return {
                    **update,
                    **_blocked(f"{reason} Last failure:\n{result.output}"),
                }
            reason = (
                f"PhaseGreen edited nothing in {no_edit_attempts} "
                "consecutive attempts while the tests kept failing; "
                "no progress was made and independent diagnosis is required "
                "before concluding whether the implementation or a test is "
                "at fault."
            )
            if can_review_failure(rt, state, result):
                return route_to_review(update, reason)
            return {
                **update,
                **_blocked(f"{reason} Last failure:\n{result.output}"),
            }
        if investigation_stalled and can_review_failure(rt, state, result):
            reason = (
                "PhaseGreen stopped at the investigation limit while tests "
                "continued failing; running independent failure review."
            )
            return route_to_review(update, reason)
        if repeated_failures >= MAX_REPEATED_FAILURES:
            reason = (
                f"The same test failure repeated {repeated_failures} "
                "times: the agent is not converging, so another "
                "PhaseGreen attempt is unlikely to help. Inspect the test "
                "and the task's acceptance criteria, then resume."
            )
            if can_review_failure(rt, state, result):
                return route_to_review(update, reason)
            return {
                **update,
                **_blocked(f"{reason}\n{result.output}"),
            }
        if retries >= limits.max_green_retries:
            return {
                **update,
                **_blocked(
                    f"Tests still failing after {retries} PhaseGreen "
                    f"attempts ({result.outcome})."
                ),
            }
        return {**update, "route": "phase_green"}

    def syntax_recovery(state: TDDTaskState) -> dict[str, Any]:
        attempt = state.syntax_retries + 1
        issue = state.syntax_error
        assert issue is not None
        owned = set(state.task.mutates_modules)
        policy = AccessPolicy.for_paths(
            "syntax_recovery", {issue.filepath} & owned
        )
        update = run_agent(
            state,
            "syntax_recovery",
            lambda: rt.suite.syntax_recovery(
                state.task,
                issue,
                attempt,
                limits.max_syntax_retries,
                rt.tool_config(state.worktree_path, policy),
                hook(state, "syntax_recovery"),
            ),
            "verify_green",
        )
        if update["route"] == HUMAN_BLOCKER_GATE:
            return update
        return {**update, "syntax_retries": attempt}

    def human_blocker_gate(state: TDDTaskState) -> dict[str, Any]:
        decision = state.human_decision
        cleared: dict[str, Any] = {
            "human_decision": None,
            "blocker_reason": "",
            "status": TaskStatus.RUNNING,
            "recovery": None,
            # A human decision starts a fresh attempt: the no-edit streak must
            # not re-block the task on its very next verification.
            "no_edit_attempts": 0,
            "failure_signature": "",
            "repeated_failures": 0,
            "test_defect": None,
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
            if decision.action == "resume":
                # Re-verify the same candidate; retry budgets are untouched.
                return {**cleared, "route": recovery.resume_node}
            if recovery.kind in (RecoveryKind.INFRA, RecoveryKind.HALTED):
                # An agent cannot repair the environment.
                return stay
        counters = {"red_retries": 0, "green_retries": 0, "syntax_retries": 0}
        red = state.phase is TDDPhase.RED
        if decision.action == "retry":
            agent = "phase_red" if red else "phase_green"
            if recovery is not None:
                agent = AGENT_FOR.get(recovery.resume_node, agent)
            return {
                **cleared,
                **counters,
                "feedback": guidance,
                "route": agent,
            }
        # "resume": the human fixed the worktree; re-verify before moving on.
        return {
            **cleared,
            **counters,
            "route": "verify_red" if red else "verify_green",
        }

    def run_review_agent[T: BaseModel](
        state: TDDTaskState,
        node: TaskAgentNode,
        schema: type[T],
        result_key: str,
        invoke: Callable[[], AgentRun[T]],
        fallback_reason: str,
        exhausted_note: str,
        error_prefix: str,
        *,
        cleanup_on_abort: bool = False,
    ) -> tuple[tuple[T | None, int, float] | None, dict[str, Any] | None]:
        """Run a budgeted read-only review agent with replay accounting."""
        halted = rt.halts.reason(state.session_id)
        if halted is not None:
            rt.audit(state.session_id).task(
                state.task.task_id,
                "task_halted",
                node=node,
                reason=halted,
            )
            recovery = TaskRecovery(kind=RecoveryKind.HALTED, resume_node=node)
            return None, {
                "recovery": recovery,
                **_blocked(
                    "Stopped before calling the agent: another task could "
                    f"not run tests.\n{halted}"
                ),
            }
        worktree = Path(state.worktree_path)
        op = operation_id(state, node)
        prior_entry = operations.entry_of(worktree, op)
        prior = (
            prior_entry.result
            if prior_entry and prior_entry.state == "completed"
            else None
        )
        prior_attempts = (
            prior_entry.attempt
            if prior_entry
            and prior_entry.state in ("started", "retry_authorized")
            else 0
        )
        effective_used_calls = (
            state.recovery_budget.review_calls_used + prior_attempts
        )
        if prior is None:
            if effective_used_calls >= rt.config.recovery.max_review_calls:
                if cleanup_on_abort:
                    cleanup_recovery_worktree(rt, state)
                budget = state.recovery_budget.model_copy(
                    update={"review_calls_used": effective_used_calls}
                )
                return None, {
                    "recovery_budget": budget,
                    **_blocked(
                        format_diagnosis_blocker(
                            state,
                            state.failure_diagnosis,
                            fallback_reason,
                            exhausted_note,
                        )
                    ),
                }
            if (
                state.recovery_budget.active_seconds_used
                >= rt.config.recovery.max_active_seconds
            ):
                if cleanup_on_abort:
                    cleanup_recovery_worktree(rt, state)
                return None, _blocked(
                    format_diagnosis_blocker(
                        state,
                        state.failure_diagnosis,
                        fallback_reason,
                        "Automatic recovery active time budget is exhausted.",
                    )
                )
        started = time.monotonic()
        try:
            _run, done = operations.run_once(
                worktree,
                op,
                invoke,
                lambda r: {
                    "summary": r.summary,
                    "outcome": r.outcome.value,
                    "stop_cause": getattr(
                        r, "stop_cause", AgentStopCause.COMPLETED
                    ).value,
                    "execution": (
                        r.execution.model_dump(mode="json")
                        if getattr(r, "execution", None) is not None
                        else None
                    ),
                    result_key: (
                        r.output.model_dump(mode="json")
                        if r.output is not None
                        else None
                    ),
                },
                read_only=True,
                audit=hook(state, node),
            )
        except Exception as exc:
            if cleanup_on_abort:
                cleanup_recovery_worktree(rt, state)
            elapsed = round(time.monotonic() - started, 3)
            budget = state.recovery_budget.model_copy(
                update={
                    "review_calls_used": effective_used_calls + 1,
                    "active_seconds_used": round(
                        state.recovery_budget.active_seconds_used + elapsed, 3
                    ),
                    "last_stage": f"{node}_failed",
                }
            )
            diag_context = state.failure_diagnosis if cleanup_on_abort else None
            return None, {
                "agent_runs": state.agent_runs + 1,
                "recovery_budget": budget,
                **_blocked(
                    format_diagnosis_blocker(
                        state,
                        diag_context,
                        fallback_reason,
                        f"{error_prefix}: {exc}",
                    )
                ),
            }
        raw_out = done.get(result_key)
        parsed = schema.model_validate(raw_out) if raw_out else None
        raw_exec = done.get("execution")
        exec_summary = (
            AgentExecutionSummary.model_validate(raw_exec) if raw_exec else None
        )
        elapsed = (
            exec_summary.elapsed_seconds
            if exec_summary is not None
            else round(time.monotonic() - started, 3)
        )
        used_calls = effective_used_calls + (0 if prior is not None else 1)
        used_time = round(
            state.recovery_budget.active_seconds_used
            + (0.0 if prior is not None else elapsed),
            3,
        )
        return (parsed, used_calls, used_time), None

    def review_failure(state: TDDTaskState) -> dict[str, Any]:
        """Run an independent read-only review of why verification stalled."""
        worktree = Path(state.worktree_path)
        fallback_reason = (
            state.recovery_budget.rejection_reason
            or "Task verification stalled."
        )
        reviewed, blocked = run_review_agent(
            state,
            "review_failure",
            FailureDiagnosis,
            "diagnosis",
            lambda: rt.suite.failure_review(
                state.task,
                state.contracts,
                build_failure_evidence_brief(rt, state),
                rt.tool_config(
                    state.worktree_path,
                    AccessPolicy.for_paths("failure_review", ()),
                ),
                hook(state, "review_failure"),
            ),
            fallback_reason,
            "Independent failure review allowance is exhausted.",
            "Independent failure review could not complete",
        )
        if blocked is not None:
            return blocked
        assert reviewed is not None
        diagnosis, used_calls, used_time = reviewed
        base_update: dict[str, Any] = {
            "agent_runs": state.agent_runs + 1,
            "failure_diagnosis": diagnosis,
        }
        if diagnosis is None:
            budget = state.recovery_budget.model_copy(
                update={
                    "review_calls_used": used_calls,
                    "active_seconds_used": used_time,
                    "last_stage": "review_inconclusive",
                }
            )
            return {
                **base_update,
                "recovery_budget": budget,
                **_blocked(
                    format_diagnosis_blocker(
                        state,
                        None,
                        fallback_reason,
                        "Independent failure review returned no structured "
                        "diagnosis.",
                    )
                ),
            }
        can_repair, deny_note = can_attempt_test_repair(
            rt,
            state.model_copy(
                update={
                    "recovery_budget": state.recovery_budget.model_copy(
                        update={
                            "review_calls_used": used_calls,
                            "active_seconds_used": used_time,
                        }
                    )
                }
            ),
            diagnosis,
        )
        if not can_repair:
            # If the reviewer concluded the implementation is at fault and a
            # directed green retry is still available within budget, allow one
            # focused PhaseGreen retry with the reviewer's guidance.
            if (
                rt.config.recovery.test_defects is TestDefectMode.AUTOMATIC
                and diagnosis.category is FailureCategory.IMPLEMENTATION_ISSUE
                and state.recovery_budget.directed_green_retries_used
                < rt.config.recovery.max_directed_green_retries
                and state.green_retries < limits.max_green_retries
            ):
                budget = state.recovery_budget.model_copy(
                    update={
                        "review_calls_used": used_calls,
                        "active_seconds_used": used_time,
                        "directed_green_retries_used": (
                            state.recovery_budget.directed_green_retries_used
                            + 1
                        ),
                        "last_stage": "directed_green_retry",
                    }
                )
                guidance = (
                    "Independent failure review concluded the tests are valid "
                    "and the implementation is incomplete: "
                    f"{diagnosis.summary}\n"
                    f"Recommended action: {diagnosis.proposed_action}\n\n"
                    f"{state.feedback}"
                )
                return {
                    **base_update,
                    "recovery_budget": budget,
                    "no_edit_attempts": 0,
                    "repeated_failures": 0,
                    "test_defect": None,
                    "feedback": guidance,
                    "route": "phase_green",
                }
            budget = state.recovery_budget.model_copy(
                update={
                    "review_calls_used": used_calls,
                    "active_seconds_used": used_time,
                    "last_stage": "review_blocked",
                    "rejection_reason": deny_note,
                }
            )
            return {
                **base_update,
                "recovery_budget": budget,
                **_blocked(
                    format_diagnosis_blocker(
                        state, diagnosis, fallback_reason, deny_note
                    )
                ),
            }
        approved_files = approved_repair_files(state, diagnosis)
        live_snap = git.snapshot_tree(worktree)
        candidate_wt = prepare_recovery_worktree(rt, state, state.start_commit)
        budget = state.recovery_budget.model_copy(
            update={
                "review_calls_used": used_calls,
                "active_seconds_used": used_time,
                "candidate_worktree": str(candidate_wt),
                "candidate_files": approved_files,
                "live_tree_head": live_snap.head,
                "live_tree_digest": tree_snapshot_digest(live_snap),
                "last_stage": "repair_tests",
                "rejection_reason": "",
            }
        )
        return {
            **base_update,
            "recovery_budget": budget,
            "route": "repair_tests",
        }

    def repair_tests(state: TDDTaskState) -> dict[str, Any]:
        """Run the test-only repair agent inside the disposable worktree."""
        halted = rt.halts.reason(state.session_id)
        if halted is not None:
            rt.audit(state.session_id).task(
                state.task.task_id,
                "task_halted",
                node="repair_tests",
                reason=halted,
            )
            recovery = TaskRecovery(
                kind=RecoveryKind.HALTED, resume_node="repair_tests"
            )
            return {
                "recovery": recovery,
                **_blocked(
                    "Stopped before calling the agent: another task could "
                    f"not run tests.\n{halted}"
                ),
            }
        worktree = Path(state.worktree_path)
        diagnosis = state.failure_diagnosis
        assert diagnosis is not None
        fallback = "Automatic test repair was rejected."
        op = operation_id(state, "repair_tests")
        prior_entry = operations.entry_of(worktree, op)
        prior = (
            prior_entry.result
            if prior_entry and prior_entry.state == "completed"
            else None
        )
        if prior is None:
            if (
                state.recovery_budget.repair_attempts_used
                >= rt.config.recovery.max_repair_attempts
            ):
                cleanup_recovery_worktree(rt, state)
                return _blocked(
                    format_diagnosis_blocker(
                        state,
                        diagnosis,
                        fallback,
                        "Task test-repair attempt allowance is exhausted.",
                    )
                )
            if (
                state.recovery_budget.active_seconds_used
                >= rt.config.recovery.max_active_seconds
            ):
                cleanup_recovery_worktree(rt, state)
                return _blocked(
                    format_diagnosis_blocker(
                        state,
                        diagnosis,
                        fallback,
                        "Automatic recovery active time budget is exhausted.",
                    )
                )
        approved = (
            state.recovery_budget.candidate_files
            or approved_repair_files(state, diagnosis)
        )
        candidate_wt = (
            Path(state.recovery_budget.candidate_worktree)
            if state.recovery_budget.candidate_worktree
            else recovery_worktree_path(rt, state)
        )
        # Re-entering repair_tests after a later stage (e.g. a human gate retry
        # on verify_repaired_*) must start from a clean baseline worktree, not
        # one holding copied owned modules or test side effects. An explicitly
        # authorized retry of an interrupted repair_tests run keeps its tree.
        reentering = (
            prior_entry is None
            and state.recovery_budget.last_stage != "repair_tests"
        )
        if not candidate_wt.is_dir() or reentering:
            candidate_wt = prepare_recovery_worktree(
                rt, state, state.start_commit
            )
        policy = AccessPolicy.for_paths("test_repair", approved)
        cache = cache_test_files(candidate_wt, approved)
        started = time.monotonic()
        try:
            _run, done = operations.run_once(
                worktree,
                op,
                lambda: rt.suite.test_repair(
                    state.task,
                    state.contracts,
                    diagnosis,
                    cache,
                    state.latest_test_result.output
                    if state.latest_test_result
                    else state.feedback,
                    rt.tool_config(candidate_wt, policy, worktree),
                    hook(state, "repair_tests"),
                ),
                lambda r: {
                    "summary": r.summary,
                    "outcome": r.outcome.value,
                    "stop_cause": getattr(
                        r, "stop_cause", AgentStopCause.COMPLETED
                    ).value,
                    "execution": (
                        r.execution.model_dump(mode="json")
                        if getattr(r, "execution", None) is not None
                        else None
                    ),
                    "files_edited": r.files_edited,
                },
                audit=hook(state, "repair_tests"),
            )
        except operations.UncertainOperation as exc:
            recovery = TaskRecovery(
                kind=RecoveryKind.UNCERTAIN_OPERATION,
                resume_node="repair_tests",
                operation=exc.operation,
                attempt=exc.attempt,
            )
            return {"recovery": recovery, **_blocked(str(exc))}
        except ProviderRequestError as exc:
            recovery = TaskRecovery(
                kind=RecoveryKind.PROVIDER_REJECTED, resume_node="repair_tests"
            )
            reason = f"{exc}. The agent made no edits; retry runs it again."
            return {"recovery": recovery, **_blocked(reason)}
        raw_exec = done.get("execution")
        exec_summary = (
            AgentExecutionSummary.model_validate(raw_exec) if raw_exec else None
        )
        elapsed = (
            exec_summary.elapsed_seconds
            if exec_summary is not None
            else round(time.monotonic() - started, 3)
        )
        budget = state.recovery_budget.model_copy(
            update={
                "repair_attempts_used": (
                    state.recovery_budget.repair_attempts_used
                    + (0 if prior is not None else 1)
                ),
                "active_seconds_used": round(
                    state.recovery_budget.active_seconds_used
                    + (0.0 if prior is not None else elapsed),
                    3,
                ),
                "candidate_worktree": str(candidate_wt),
                "candidate_files": approved,
                "last_stage": "verify_repaired_red",
            }
        )
        return {
            "agent_runs": state.agent_runs + 1,
            "summary": done["summary"],
            "recovery_budget": budget,
            "route": "verify_repaired_red",
        }

    def verify_repaired_red(state: TDDTaskState) -> dict[str, Any]:
        """Negative control: repaired tests must fail on baseline stubs."""
        live_wt = Path(state.worktree_path)
        candidate_wt = Path(
            state.recovery_budget.candidate_worktree
            or recovery_worktree_path(rt, state)
        )
        approved = state.recovery_budget.candidate_files
        diagnosis = state.failure_diagnosis
        fallback = "Automatic test repair was rejected."
        if not candidate_wt.is_dir() or not state.start_commit:
            cleanup_recovery_worktree(rt, state)
            return _blocked(
                format_diagnosis_blocker(
                    state,
                    diagnosis,
                    fallback,
                    "Disposable recovery worktree or start_commit is missing.",
                )
            )
        restore_baseline_modules(
            candidate_wt, state.start_commit, state.task.mutates_modules
        )
        _, violations = validate_candidate_tests(
            rt, live_wt, candidate_wt, approved, state.task.test_files
        )
        if violations:
            cleanup_recovery_worktree(rt, state)
            return _blocked(
                format_diagnosis_blocker(
                    state,
                    diagnosis,
                    fallback,
                    "Candidate test repair violated safety constraints:\n- "
                    + "\n- ".join(violations),
                )
            )
        bounded_runner, _ = bounded_test_runner(rt, state.recovery_budget)
        if bounded_runner is None:
            cleanup_recovery_worktree(rt, state)
            return _blocked(
                format_diagnosis_blocker(
                    state,
                    diagnosis,
                    fallback,
                    "Automatic recovery active time budget is exhausted.",
                )
            )
        guarded = run_guarded(
            bounded_runner,
            candidate_wt,
            rt.driver.test_targets(state.task.test_files),
            hook(state, "verify_repaired_red"),
        )
        paused = check_pause(state, guarded, "verify_repaired_red")
        if paused is not None:
            return paused
        result = guarded.result
        budget = state.recovery_budget.model_copy(
            update={
                "active_seconds_used": round(
                    state.recovery_budget.active_seconds_used
                    + result.duration_seconds,
                    3,
                ),
                "last_stage": "verify_repaired_green",
            }
        )
        verdict = evaluate_red(result)
        if verdict.accepted:
            foreign = foreign_stubs(
                result,
                rt.driver.test_profile,
                state.task.mutates_modules,
                [c.module_path for c in state.contracts],
            )
            if foreign:
                verdict = RedVerdict(False, foreign_stub_reason(state, foreign))
        if not verdict.accepted:
            cleanup_recovery_worktree(rt, state)
            return {
                "recovery_budget": budget,
                **_blocked(
                    format_diagnosis_blocker(
                        state,
                        diagnosis,
                        fallback,
                        "Repaired tests failed negative-control verification "
                        f"against baseline stubs: {verdict.reason}",
                    )
                ),
            }
        operations.record(
            live_wt,
            operation_id(state, "verify_repaired_red"),
            {"red_result": result.model_dump(mode="json")},
        )
        return {
            "recovery_budget": budget,
            "route": "verify_repaired_green",
        }

    def verify_repaired_green(state: TDDTaskState) -> dict[str, Any]:
        """Verify repaired tests on current implementation twice."""
        live_wt = Path(state.worktree_path)
        candidate_wt = Path(
            state.recovery_budget.candidate_worktree
            or recovery_worktree_path(rt, state)
        )
        diagnosis = state.failure_diagnosis
        fallback = "Automatic test repair was rejected."
        if not candidate_wt.is_dir():
            return _blocked(
                format_diagnosis_blocker(
                    state,
                    diagnosis,
                    fallback,
                    "Disposable recovery worktree is missing.",
                )
            )
        copy_owned_modules(live_wt, candidate_wt, state.task.mutates_modules)
        runs: list[TestResult] = []
        spent = state.recovery_budget.active_seconds_used
        for _ in range(2):
            temp_budget = state.recovery_budget.model_copy(
                update={"active_seconds_used": spent}
            )
            bounded_runner, _ = bounded_test_runner(rt, temp_budget)
            if bounded_runner is None:
                cleanup_recovery_worktree(rt, state)
                return _blocked(
                    format_diagnosis_blocker(
                        state,
                        diagnosis,
                        fallback,
                        "Automatic recovery active time budget is exhausted.",
                    )
                )
            guarded = run_guarded(
                bounded_runner,
                candidate_wt,
                rt.driver.test_targets(state.task.test_files),
                hook(state, "verify_repaired_green"),
            )
            paused = check_pause(state, guarded, "verify_repaired_green")
            if paused is not None:
                return paused
            runs.append(guarded.result)
            spent = round(spent + guarded.result.duration_seconds, 3)
            if not guarded.result.passed:
                break
        budget = state.recovery_budget.model_copy(
            update={
                "active_seconds_used": spent,
                "last_stage": "review_test_repair",
            }
        )
        sig_first = failure_signature(runs[0], rt.driver.test_profile)
        if len(runs) == 2 and (
            runs[0].outcome != runs[1].outcome
            or sig_first != failure_signature(runs[1], rt.driver.test_profile)
        ):
            cleanup_recovery_worktree(rt, state)
            return {
                "recovery_budget": budget,
                **_blocked(
                    format_diagnosis_blocker(
                        state,
                        diagnosis,
                        fallback,
                        "Repaired tests are non-deterministic across repeated "
                        "runs.",
                    )
                ),
            }
        if (
            not runs[0].passed
            and state.failure_signature
            and sig_first == state.failure_signature
        ):
            cleanup_recovery_worktree(rt, state)
            return {
                "recovery_budget": budget,
                **_blocked(
                    format_diagnosis_blocker(
                        state,
                        diagnosis,
                        fallback,
                        "Repaired tests still fail with the identical failure "
                        "signature.",
                    )
                ),
            }
        if runs[0].outcome in (
            TestOutcome.COMPILATION_ERROR,
            TestOutcome.UNDEFINED_NAME,
            TestOutcome.RUNTIME_ERROR,
            TestOutcome.NO_TESTS,
            TestOutcome.TIMEOUT,
            TestOutcome.OUTPUT_LIMIT,
        ):
            cleanup_recovery_worktree(rt, state)
            return {
                "recovery_budget": budget,
                **_blocked(
                    format_diagnosis_blocker(
                        state,
                        diagnosis,
                        fallback,
                        "Repaired tests produced an invalid test outcome: "
                        f"{runs[0].outcome.value}.",
                    )
                ),
            }
        operations.record(
            live_wt,
            operation_id(state, "verify_repaired_green"),
            {"green_runs": [r.model_dump(mode="json") for r in runs]},
        )
        return {
            "recovery_budget": budget,
            "route": "review_test_repair",
        }

    def review_test_repair(state: TDDTaskState) -> dict[str, Any]:
        """Independent review of the candidate test diff and test runs."""
        live_wt = Path(state.worktree_path)
        candidate_wt = Path(
            state.recovery_budget.candidate_worktree
            or recovery_worktree_path(rt, state)
        )
        diagnosis = state.failure_diagnosis
        assert diagnosis is not None
        fallback = "Automatic test repair was not approved."
        approved = state.recovery_budget.candidate_files
        op = operation_id(state, "review_test_repair")
        if operations.completed(live_wt, op) is None and (
            not candidate_wt.is_dir() or not state.start_commit
        ):
            cleanup_recovery_worktree(rt, state)
            return _blocked(
                format_diagnosis_blocker(
                    state,
                    diagnosis,
                    fallback,
                    "Disposable recovery worktree or start_commit is missing.",
                )
            )

        def invoke_candidate_review() -> AgentRun[CandidateReviewVerdict]:
            restore_baseline_modules(
                candidate_wt, state.start_commit, state.task.mutates_modules
            )
            prefix = f"{state.session_id}:{state.task.task_id}"
            red_rec = operations.completed(
                live_wt, f"{prefix}:verify_repaired_red:{state.agent_runs}"
            )
            green_rec = operations.completed(
                live_wt, f"{prefix}:verify_repaired_green:{state.agent_runs}"
            )
            red_res = (
                TestResult.model_validate(red_rec["red_result"])
                if red_rec and "red_result" in red_rec
                else state.latest_test_result
            )
            fallback_runs = (
                [state.latest_test_result] if state.latest_test_result else []
            )
            green_runs = (
                [TestResult.model_validate(r) for r in green_rec["green_runs"]]
                if green_rec and "green_runs" in green_rec
                else fallback_runs
            )
            assert red_res is not None
            brief = build_candidate_review_brief(
                live_wt, candidate_wt, approved, red_res, green_runs
            )
            return rt.suite.review_test_repair(
                state.task,
                state.contracts,
                diagnosis,
                brief,
                rt.tool_config(
                    candidate_wt,
                    AccessPolicy.for_paths("failure_review", ()),
                    live_wt,
                ),
                hook(state, "review_test_repair"),
            )

        reviewed, blocked = run_review_agent(
            state,
            "review_test_repair",
            CandidateReviewVerdict,
            "verdict",
            invoke_candidate_review,
            fallback,
            "Independent candidate review allowance is exhausted.",
            "Independent candidate review failed",
            cleanup_on_abort=True,
        )
        if blocked is not None:
            return blocked
        assert reviewed is not None
        verdict, used_calls, used_time = reviewed
        budget = state.recovery_budget.model_copy(
            update={
                "review_calls_used": used_calls,
                "active_seconds_used": used_time,
                "last_stage": "adopt_test_repair",
            }
        )
        if verdict is None or not verdict.approved:
            cleanup_recovery_worktree(rt, state)
            reasons = (
                "; ".join(verdict.rejection_reasons)
                if verdict and verdict.rejection_reasons
                else (verdict.summary if verdict else "no verdict returned")
            )
            return {
                "agent_runs": state.agent_runs + 1,
                "candidate_review": verdict,
                "recovery_budget": budget,
                **_blocked(
                    format_diagnosis_blocker(
                        state,
                        diagnosis,
                        fallback,
                        f"Candidate review rejected the test repair: {reasons}",
                    )
                ),
            }
        return {
            "agent_runs": state.agent_runs + 1,
            "candidate_review": verdict,
            "recovery_budget": budget,
            "route": "adopt_test_repair",
        }

    def adopt_test_repair(state: TDDTaskState) -> dict[str, Any]:
        """Adopt the approved test-only patch into the live task worktree."""
        live_wt = Path(state.worktree_path)
        candidate_wt = Path(
            state.recovery_budget.candidate_worktree
            or recovery_worktree_path(rt, state)
        )
        diagnosis = state.failure_diagnosis
        approved = state.recovery_budget.candidate_files
        adopt_op = operation_id(state, "adopt_test_repair")

        def finalized(sha: str, digest: str) -> dict[str, Any]:
            cleanup_recovery_worktree(rt, state)
            budget = state.recovery_budget.model_copy(
                update={
                    "candidate_worktree": "",
                    "last_stage": "adopted",
                }
            )
            return {
                "red_commit": sha,
                "accepted_test_digest": digest,
                "file_cache": cache_test_files(live_wt, state.task.test_files),
                "recovery_budget": budget,
                "no_edit_attempts": 0,
                "failure_signature": "",
                "repeated_failures": 0,
                "test_defect": None,
                "green_commit": "",
                "route": "verify_green",
            }

        already = operations.completed(live_wt, adopt_op)
        if already is not None:
            return finalized(already["sha"], already["digest"])
        live_snap = git.snapshot_tree(live_wt)
        if (
            state.recovery_budget.live_tree_digest
            and tree_snapshot_digest(live_snap)
            != state.recovery_budget.live_tree_digest
        ):
            cleanup_recovery_worktree(rt, state)
            return _blocked(
                format_diagnosis_blocker(
                    state,
                    diagnosis,
                    "Refusing to adopt automatic test repair: the task "
                    "worktree changed while recovery was running.",
                )
            )
        restore_baseline_modules(
            candidate_wt, state.start_commit, state.task.mutates_modules
        )
        updated_contents, violations = validate_candidate_tests(
            rt, live_wt, candidate_wt, approved, state.task.test_files
        )
        if violations:
            cleanup_recovery_worktree(rt, state)
            return _blocked(
                format_diagnosis_blocker(
                    state,
                    diagnosis,
                    "Refusing to adopt automatic test repair.",
                    "; ".join(violations),
                )
            )
        for rel, content in updated_contents.items():
            _atomic_write(live_wt / rel, content)
        sha = git.commit_all(
            live_wt,
            git.with_operation(
                f"test({state.task.task_id}): repair defective test",
                adopt_op,
            ),
            paths=sorted(updated_contents),
        ) or git.head_commit(live_wt)
        digest = test_files_digest(live_wt, state.task.test_files)
        operations.record(live_wt, adopt_op, {"sha": sha, "digest": digest})
        return finalized(sha, digest)

    def phase_refactor(state: TDDTaskState) -> dict[str, Any]:
        policy = green_policy(state.task, "phase_refactor")
        return run_agent(
            state,
            "phase_refactor",
            lambda: rt.suite.phase_refactor(
                state.task,
                rt.tool_config(state.worktree_path, policy),
                hook(state, "phase_refactor"),
            ),
            "verify_refactor",
        )

    def verify_refactor(state: TDDTaskState) -> dict[str, Any]:
        worktree = Path(state.worktree_path)
        policy = green_policy(state.task, "phase_refactor")
        outcome_op = operation_id(state, "verify_refactor")
        decided = operations.completed(worktree, outcome_op)
        if decided is not None:
            return {"summary": decided["note"], "route": "finalize"}
        changed = git.changed_paths(worktree)
        broken = (
            find_syntax_issue(rt, worktree)
            or policy.unexpected(changed)
            or broken_interface(state, "verify_refactor")
        )
        guarded = (
            None
            if broken
            else run_guarded(
                runner,
                worktree,
                rt.driver.test_targets(state.task.test_files),
                hook(state, "verify_refactor"),
            )
        )
        if guarded is not None:
            paused = check_pause(state, guarded, "verify_refactor")
            if paused is not None:
                return paused
        if guarded is None or not guarded.result.passed:
            git.hard_reset(worktree, state.green_commit)
            note = (
                "Refactor reverted (broke syntax, ownership, the module "
                "interface or tests)."
            )
        else:
            git.commit_all(
                worktree,
                git.with_operation(
                    f"refactor({state.task.task_id}): refactor phase",
                    outcome_op,
                ),
                paths=changed,
            )
            note = state.summary or "Refactor applied."
        operations.record(worktree, outcome_op, {"note": note})
        return {"summary": note, "route": "finalize"}

    def finalize(state: TDDTaskState) -> dict[str, Any]:
        return {
            "status": TaskStatus.COMPLETED,
            "phase": TDDPhase.DONE,
            "route": END,
        }

    graph = StateGraph(TDDTaskState)
    nodes = {
        "prepare_dependencies": (
            prepare_dependencies,
            Activity("🔗", "Merging dependency branches"),
        ),
        "phase_red": (
            phase_red,
            Activity("🔴", "Writing failing tests"),
        ),
        "verify_red": (
            verify_red,
            Activity("🧪", "Verifying red phase tests"),
        ),
        "phase_green": (
            phase_green,
            Activity("🟢", "Implementing solution"),
        ),
        "verify_green": (
            verify_green,
            Activity("🧪", "Verifying green phase tests"),
        ),
        "syntax_recovery": (
            syntax_recovery,
            Activity("🛠️", "Fixing syntax error"),
        ),
        HUMAN_BLOCKER_GATE: (
            human_blocker_gate,
            Activity("🚦", "Applying human decision"),
        ),
        "review_failure": (
            review_failure,
            Activity("🔬", "Reviewing task failure"),
        ),
        "repair_tests": (
            repair_tests,
            Activity("🧪", "Repairing defective test"),
        ),
        "verify_repaired_red": (
            verify_repaired_red,
            Activity("🧪", "Verifying repaired test baseline"),
        ),
        "verify_repaired_green": (
            verify_repaired_green,
            Activity("🧪", "Verifying repaired test stability"),
        ),
        "review_test_repair": (
            review_test_repair,
            Activity("🔎", "Reviewing test repair candidate"),
        ),
        "adopt_test_repair": (
            adopt_test_repair,
            Activity("📝", "Adopting validated test repair"),
        ),
        "phase_refactor": (
            phase_refactor,
            Activity("✨", "Refactoring implementation"),
        ),
        "verify_refactor": (
            verify_refactor,
            Activity("🧪", "Verifying refactor tests"),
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
        "prepare_dependencies", by_route, ["phase_red", HUMAN_BLOCKER_GATE]
    )
    for agent, verify in (
        ("phase_red", "verify_red"),
        ("phase_green", "verify_green"),
        ("syntax_recovery", "verify_green"),
        ("phase_refactor", "verify_refactor"),
    ):
        graph.add_conditional_edges(
            agent, by_route, [verify, HUMAN_BLOCKER_GATE]
        )
    graph.add_conditional_edges(
        "verify_red", by_route, ["phase_green", "phase_red", HUMAN_BLOCKER_GATE]
    )
    graph.add_conditional_edges(
        "verify_green",
        by_route,
        [
            "phase_refactor",
            "phase_green",
            "syntax_recovery",
            "review_failure",
            HUMAN_BLOCKER_GATE,
        ],
    )
    graph.add_conditional_edges(
        "review_failure",
        by_route,
        ["repair_tests", "phase_green", HUMAN_BLOCKER_GATE],
    )
    graph.add_conditional_edges(
        "repair_tests",
        by_route,
        ["verify_repaired_red", HUMAN_BLOCKER_GATE],
    )
    graph.add_conditional_edges(
        "verify_repaired_red",
        by_route,
        ["verify_repaired_green", HUMAN_BLOCKER_GATE],
    )
    graph.add_conditional_edges(
        "verify_repaired_green",
        by_route,
        ["review_test_repair", HUMAN_BLOCKER_GATE],
    )
    graph.add_conditional_edges(
        "review_test_repair",
        by_route,
        ["adopt_test_repair", HUMAN_BLOCKER_GATE],
    )
    graph.add_conditional_edges(
        "adopt_test_repair",
        by_route,
        ["verify_green", HUMAN_BLOCKER_GATE],
    )
    graph.add_conditional_edges(
        HUMAN_BLOCKER_GATE,
        by_route,
        [
            "phase_red",
            "prepare_dependencies",
            "phase_green",
            "syntax_recovery",
            "phase_refactor",
            "review_failure",
            "repair_tests",
            "verify_repaired_red",
            "verify_repaired_green",
            "review_test_repair",
            "verify_red",
            "verify_green",
            "verify_refactor",
            HUMAN_BLOCKER_GATE,
            END,
        ],
    )
    graph.add_conditional_edges(
        "verify_refactor", by_route, ["finalize", HUMAN_BLOCKER_GATE]
    )
    graph.add_edge("finalize", END)
    return graph.compile(
        checkpointer=checkpointer, interrupt_before=[HUMAN_BLOCKER_GATE]
    )
