"""Per-task TDD subgraph: the builder's Red and Green turns, then refactor.

Green may amend a test through `amend_test`; the amendment is verified
(`verify_amendment`) and independently reviewed (`review_amendment`) before
the amended tests decide whether the task is green.
"""

from __future__ import annotations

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
from faberflow.graph.test_amendment import (
    MAX_DIFF_CHARS,
    accepted_source,
    amended_files,
    amendment_diff,
    cleanup_control_worktree,
    prepare_control_worktree,
    restore_accepted_tests,
    review_brief,
    test_files_digest,
    tests_amended,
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
    AmendmentVerdict,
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
    TestAmendment,
    TestOutcome,
    TestPlan,
)
from faberflow.test_cases import (
    amendment_controls,
    coverage_errors,
    scope_errors,
    untagged_tests,
)

HUMAN_BLOCKER_GATE = "human_blocker_gate"
MAX_CACHED_FILE_CHARS = 20_000
AGENT_FOR: dict[str, TaskAgentNode] = {
    "verify_red": "phase_red",
    "verify_green": "phase_green",
    "verify_amendment": "phase_green",
    "verify_refactor": "phase_refactor",
}
MAX_RED_NOTES_CHARS = 6_000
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
        "call `amend_test` if a test contradicts the acceptance criteria.\n\n"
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
    "tools, or call `amend_test` if a test contradicts the acceptance "
    "criteria.\n\n"
)
# Identical failures despite edits suggest a test may be wrong: the builder
# can amend it, so the feedback says so before the task blocks.
REPEATED_FAILURE_NOTE = (
    "The same tests failed the same way as in your previous attempt. If one "
    "of them contradicts the acceptance criteria or the test plan, correct "
    "it with `amend_test`; otherwise change the implementation's approach."
    "\n\n"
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


def builder_policy(task: TechnicalTask, plan: TestPlan | None) -> AccessPolicy:
    return AccessPolicy.for_builder("phase_green", task, plan)


def red_notes(summary: str, output: str) -> str:
    """What the Red turn concluded and saw, for the Green turn to continue."""
    notes = (
        f"Your closing note:\n{summary.strip() or '(none)'}\n\n"
        f"Accepted red-phase failure:\n```\n{output.strip()}\n```"
    )
    return notes[:MAX_RED_NOTES_CHARS]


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
    key = f"{state.session_id}:{state.task.task_id}:{node}:{state.agent_runs}"
    if node == "review_amendment":
        return f"{key}:{state.amendment_candidate}:{state.amendment_digest}"
    return key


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

    def test_sources(state: TDDTaskState) -> dict[str, str]:
        worktree = Path(state.worktree_path)
        return {
            rel: (worktree / rel).read_text(encoding="utf-8")
            for rel in state.task.test_files
            if (worktree / rel).is_file()
        }

    def case_coverage(state: TDDTaskState, candidate: str = "") -> list[str]:
        """Why the tests on disk do not implement the approved test plan."""
        if state.test_plan is None:
            return []
        try:
            return coverage_errors(
                rt.driver,
                {
                    rel: git.file_at(Path(state.worktree_path), candidate, rel)
                    or ""
                    for rel in state.task.test_files
                }
                if candidate
                else test_sources(state),
                state.test_plan,
                {
                    rel: git.file_at(
                        Path(state.worktree_path), state.start_commit, rel
                    )
                    or ""
                    for rel in state.task.test_files
                }
                if state.start_commit
                else None,
            )
        except ASTParseError as exc:
            return [f"{exc.filepath} does not parse: {exc.message}"]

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
                    "amendments": [
                        a.model_dump(mode="json") for a in r.amendments
                    ],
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
            "amendments": state.amendments
            + [
                TestAmendment.model_validate(a)
                for a in done.get("amendments") or []
            ],
            "route": route,
        }

    def phase_red(state: TDDTaskState) -> dict[str, Any]:
        update = run_agent(
            state,
            "phase_red",
            lambda: rt.suite.phase_red(
                state.task,
                state.contracts,
                state.test_plan,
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
        coverage = case_coverage(state)
        if coverage:
            reason = "The tests do not match the approved test plan: " + (
                "; ".join(coverage)
            )
            retries = state.red_retries + 1
            update = {"red_retries": retries, "feedback": f"{prefix}{reason}"}
            if retries >= limits.max_red_retries:
                return {
                    **update,
                    **_blocked(f"PhaseRed rejected {retries} times: {reason}"),
                }
            return {**update, "route": "phase_red"}
        guarded = run_guarded(
            runner,
            worktree,
            rt.driver.test_targets(state.task.test_files, worktree),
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
            untagged = (
                untagged_tests(rt.driver, test_sources(state))
                if state.test_plan is not None
                else []
            )
            if untagged:
                rt.audit(state.session_id).task(
                    state.task.task_id, "untagged_tests", tests=untagged
                )
            return {
                "route": "phase_green",
                "phase": TDDPhase.GREEN,
                "red_commit": sha,
                "tests_commit": sha,
                "red_notes": red_notes(state.summary, result.output),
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
                state.test_plan,
                state.red_notes,
                cache_test_files(
                    Path(state.worktree_path), state.task.test_files
                )
                if state.amendments and tests_amended(state)
                else state.file_cache,
                state.feedback,
                rt.tool_config(
                    state.worktree_path,
                    builder_policy(state.task, state.test_plan),
                ),
                hook(state, "phase_green"),
            ),
            "verify_green",
        )

    def verify_green(state: TDDTaskState) -> dict[str, Any]:
        worktree = Path(state.worktree_path)
        policy = builder_policy(state.task, state.test_plan)
        changed = git.changed_paths(worktree)
        unexpected = policy.unexpected(changed)
        if unexpected:
            return _blocked(
                "Changes outside the task's owned modules: "
                f"{', '.join(unexpected)}. Revert them (tests change only "
                "through reviewed amendments) and resume."
            )
        issue = find_syntax_issue(rt, worktree)
        if issue is not None and issue.filepath in state.task.mutates_modules:
            if state.syntax_retries >= limits.max_syntax_retries:
                return {
                    "syntax_error": issue,
                    **_blocked(
                        f"Syntax failures >= {limits.max_syntax_retries}: "
                        f"{issue.filepath}: {issue.message}"
                    ),
                }
            return {"route": "syntax_recovery", "syntax_error": issue}
        if issue is not None:
            return _blocked(
                f"A test file does not parse: {issue.filepath}: "
                f"{issue.message}. Fix it and resume."
            )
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
        # Amended tests are verified and reviewed before they count: running
        # them now would let an unreviewed test decide the task is green.
        if tests_amended(state):
            return {"route": "verify_amendment", "amendment_review": None}

        guarded = run_guarded(
            runner,
            worktree,
            rt.driver.test_targets(state.task.test_files, worktree),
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
            }
        retries = state.green_retries + 1
        # Judge "did this attempt edit anything" from the agent run, not from
        # the worktree diff: failed attempts are never reverted, so `changed`
        # stays non-empty from the second attempt onwards.
        edited = bool(state.last_files_edited)
        no_edit_attempts = 0 if edited else state.no_edit_attempts + 1
        signature = failure_signature(result, rt.driver.test_profile)
        repeated_failures = (
            state.repeated_failures + 1
            if signature and signature == state.failure_signature
            else 1
        )
        notes = exhaustion_note(state) + ("" if edited else NO_GREEN_EDITS_NOTE)
        if repeated_failures > 1:
            notes += REPEATED_FAILURE_NOTE
        update |= {
            "green_retries": retries,
            "no_edit_attempts": no_edit_attempts,
            "failure_signature": signature,
            "repeated_failures": repeated_failures,
            "feedback": notes + result.output,
        }
        if no_edit_attempts >= MAX_NO_EDIT_ATTEMPTS:
            # Two very different failures look identical from the outside:
            # the agent never reached the writing step (it burned its tool
            # budget exploring, so the stubs are still untouched), or it
            # edited and the tests still fail.
            if result.outcome is TestOutcome.NOT_IMPLEMENTED:
                reason = (
                    f"PhaseGreen edited nothing in {no_edit_attempts} "
                    "consecutive attempts and the tests still fail on the "
                    "untouched stubs (NotImplementedError), so the agent "
                    "never reached the writing step. This is an exploration "
                    "or tooling failure: check the task log for repeated "
                    "fruitless searches or reads, raise "
                    "llm.max_tool_iterations, or implement the owned modules "
                    "yourself and resume."
                )
            else:
                reason = (
                    f"PhaseGreen edited nothing in {no_edit_attempts} "
                    "consecutive attempts while the tests kept failing, and "
                    "did not amend any test. Inspect the tests and the "
                    "implementation, then resume or retry with guidance."
                )
            return {
                **update,
                **_blocked(f"{reason} Last failure:\n{result.output}"),
            }
        if repeated_failures >= MAX_REPEATED_FAILURES:
            return {
                **update,
                **_blocked(
                    f"The same test failure repeated {repeated_failures} "
                    "times: the agent is not converging, so another "
                    "PhaseGreen attempt is unlikely to help. Inspect the test "
                    "and the task's acceptance criteria, then resume.\n"
                    f"{result.output}"
                ),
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
            if agent == "phase_green":
                # A fresh attempt starts from the accepted tests: unreviewed
                # amendments are discarded, never carried into it.
                restore_accepted_tests(state)
            return {
                **cleared,
                **counters,
                "amendments": [],
                **clear_candidate(),
                "feedback": guidance,
                "route": agent,
            }
        # "resume": the human fixed the worktree; re-verify before moving on.
        # Test changes present now are the human's decision (their own edit,
        # or an amendment they chose to keep), so they become the accepted
        # tests rather than another amendment to review.
        if state.amendment_candidate and not candidate_current(state):
            return {**cleared, **clear_candidate(), "route": "verify_green"}
        if not red and state.amendments and not state.amendment_candidate:
            # A syntax/interface blocker is not approval of a pending edit.
            return {**cleared, **counters, "route": "verify_green"}
        accepted = (
            {} if red else accept_tests(state, "human-approved test changes")
        )
        return {
            **cleared,
            **counters,
            **accepted,
            "route": "verify_red" if red else "verify_green",
        }

    def accept_tests(state: TDDTaskState, why: str) -> dict[str, Any]:
        """Commit the test files on disk as the task's accepted tests."""
        if not tests_amended(state):
            return {}
        worktree = Path(state.worktree_path)
        files = amended_files(state)
        rt.audit(state.session_id).task(
            state.task.task_id, "tests_accepted", files=files, reason=why
        )
        if state.amendment_candidate:
            sha = state.amendment_candidate
            git.adopt_test_commit(worktree, sha, state.task.test_files)
            digest = state.amendment_digest
        else:
            sha = git.commit_all(
                worktree, f"test({state.task.task_id}): {why}", paths=files
            ) or git.head_commit(worktree)
            digest = test_files_digest(worktree, state.task.test_files)
        return {
            "tests_commit": sha,
            "accepted_test_digest": digest,
            **clear_candidate(),
            "file_cache": cache_test_files(worktree, state.task.test_files),
            "amendments": [],
        }

    def reject_amendment(
        state: TDDTaskState, reasons: list[str]
    ) -> dict[str, Any]:
        """Discard the amendment and send the builder back to Green."""
        restored = restore_accepted_tests(state)
        bullets = "\n".join(f"- {r}" for r in reasons)
        rt.audit(state.session_id).task(
            state.task.task_id,
            "amendment_rejected",
            files=restored,
            reasons=reasons,
        )
        retries = state.green_retries + 1
        update: dict[str, Any] = {
            "green_retries": retries,
            **clear_candidate(),
            "amendments": [],
            "feedback": (
                "Your test amendment was rejected and the accepted tests were "
                f"restored:\n{bullets}\n\nImplement the owned modules "
                "against the accepted tests, or amend a test only if it "
                "really contradicts the acceptance criteria."
            ),
        }
        if retries >= limits.max_green_retries:
            return {
                **update,
                **_blocked(
                    f"Test amendment rejected after {retries} PhaseGreen "
                    f"attempts:\n{bullets}"
                ),
            }
        return {**update, "route": "phase_green"}

    def clear_candidate() -> dict[str, str]:
        return {
            "amendment_candidate": "",
            "amendment_digest": "",
            "control_evidence": "",
        }

    def candidate_current(state: TDDTaskState) -> bool:
        wt = Path(state.worktree_path)
        sha = state.amendment_candidate
        return bool(
            sha
            and test_files_digest(wt, state.task.test_files)
            == state.amendment_digest
            and git.head_commit(wt) in (sha, git.resolve_commit(wt, f"{sha}^"))
            and not git.run_git(
                wt, "diff", "--name-only", sha, "--", *state.task.test_files
            )
        )

    def verify_amendment(state: TDDTaskState) -> dict[str, Any]:
        """Deterministic checks on amended tests, then the negative control."""
        plan = state.test_plan
        if plan is None:
            return _blocked(
                "The tests changed during Green but the task has no approved "
                "test plan to check them against. Keep them with `resume` "
                "or discard them with `retry`."
            )
        wt = Path(state.worktree_path)
        if not tests_amended(state):
            return {
                **clear_candidate(),
                "amendments": [],
                "route": "verify_green",
            }
        cases = ", ".join(sorted({a.case_id for a in state.amendments}))
        candidate = git.snapshot_test_commit(
            wt,
            state.task.test_files,
            git.with_operation(
                f"test({state.task.task_id}): amend {cases}",
                operation_id(state, "verify_amendment"),
            ),
        )
        digest = test_files_digest(wt, state.task.test_files)
        candidate_fields = {
            "amendment_candidate": candidate,
            "amendment_digest": digest,
        }
        snapshot = state.model_copy(
            update={**candidate_fields, "control_evidence": ""}
        )
        if not candidate_current(snapshot):
            return {**clear_candidate(), "route": "verify_green"}
        files = git.run_git(
            wt,
            "diff",
            "--name-only",
            "--no-renames",
            "-z",
            state.tests_commit or state.red_commit,
            candidate,
            "--",
            *state.task.test_files,
        ).split("\0")[:-1]
        reasons: list[str] = []
        disagreements: list[str] = []
        controls: list[tuple[str, list[str], str]] = []
        for rel in files:
            if not git.run_git(wt, "ls-tree", candidate, "--", rel).startswith(
                ("100644 blob ", "100755 blob ")
            ):
                reasons.append(f"{rel}: a test must remain a regular file")
                continue
            before = accepted_source(state, rel)
            after = git.file_at(wt, candidate, rel) or ""
            declared = {
                a.case_id for a in state.amendments if a.filepath == rel
            } & plan.case_ids
            if not declared:
                reasons.append(f"{rel}: no amendment declared for this file")
                continue
            try:
                reasons.extend(
                    scope_errors(rt.driver, before, after, rel, declared)
                )
                reasons.extend(
                    rt.driver.test_repair_violations(before, after, rel)
                )
            except ASTParseError as exc:
                reasons.append(f"{exc.filepath}: {exc.message}")
                continue
            if not reasons:
                human, runs = amendment_controls(
                    rt.driver, before, after, rel, plan, declared, wt
                )
                disagreements.extend(human)
                controls.extend(runs)
        if not reasons:
            reasons.extend(case_coverage(state, candidate))
        if reasons:
            return reject_amendment(state, reasons)
        if not state.start_commit:
            return _blocked(
                "Cannot verify the amendment: the task's start commit is "
                "unknown. Keep it with `resume` or discard it with `retry`."
            )
        control = prepare_control_worktree(rt, state, candidate)
        evidence: list[str] = []
        result = None
        try:
            for case_id, targets, test_id in controls:
                guarded = run_guarded(
                    runner, control, targets, hook(state, "verify_amendment")
                )
                paused = check_pause(state, guarded, "verify_amendment")
                if paused is not None:
                    return paused
                result = guarded.result
                verdict = evaluate_red(result)
                if not verdict.accepted:
                    return reject_amendment(
                        state,
                        [
                            f"{case_id}: the amended tests no longer fail "
                            f"against the original stubs: {verdict.reason}"
                        ],
                    )
                foreign = foreign_stubs(
                    result,
                    rt.driver.test_profile,
                    state.task.mutates_modules,
                    [c.module_path for c in state.contracts],
                )
                if foreign:
                    return reject_amendment(
                        state, [foreign_stub_reason(state, foreign)]
                    )
                if test_id not in rt.driver.test_profile.failed_test_ids(
                    result.output
                ):
                    disagreements.append(
                        f"{case_id}: inconclusive control; no reported "
                        f"failure for {test_id}"
                    )
                else:
                    evidence.append(
                        f"{case_id}: {test_id} failed on stubs "
                        f"({result.outcome.value})"
                    )
        finally:
            cleanup_control_worktree(rt, state)
        if not candidate_current(snapshot):
            return {**clear_candidate(), "route": "verify_green"}
        if not controls:
            disagreements.append(
                "Negative control inconclusive: no isolated case to run."
            )
        if len(amendment_diff(snapshot)) > MAX_DIFF_CHARS:
            disagreements.append(
                "The complete diff exceeds the reviewer budget."
            )
        if rt.config.recovery.amendment_approval == "human":
            disagreements.append(
                "Configured amendment approval requires a human."
            )
        candidate_fields["control_evidence"] = "\n".join(evidence)
        snapshot = state.model_copy(update=candidate_fields)
        if disagreements:
            # The test plan is human-approved: changing what a case expects
            # is a plan change, which only a human may make.
            return {
                **candidate_fields,
                **_blocked(
                    "Human review required against the approved test plan:\n"
                    + "\n".join(f"- {d}" for d in disagreements)
                    + "\n\nIf the plan is wrong, keep the amendment with "
                    "`resume`; otherwise discard it with `retry`.\n\n"
                    + review_brief(snapshot, result)
                ),
            }
        return {
            **candidate_fields,
            "latest_test_result": result,
            "route": "review_amendment",
        }

    def review_amendment(state: TDDTaskState) -> dict[str, Any]:
        """Independent read-only review; always runs before an amendment."""
        plan = state.test_plan
        assert plan is not None
        node: TaskAgentNode = "review_amendment"
        if not candidate_current(state):
            return {**clear_candidate(), "route": "verify_green"}
        allowance = rt.config.recovery.max_amendment_reviews
        if state.amendment_reviews_used >= allowance:
            return _blocked(
                "The test amendment review allowance is exhausted. Inspect "
                "the amendment: keep it with `resume` or discard it with "
                "`retry`.\n\n" + review_brief(state, state.latest_test_result)
            )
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
        brief = review_brief(state, state.latest_test_result)
        try:
            _run, done = operations.run_once(
                Path(state.worktree_path),
                operation_id(state, node),
                lambda: rt.suite.amendment_review(
                    state.task,
                    plan,
                    brief,
                    rt.tool_config(
                        state.worktree_path,
                        AccessPolicy.read_only("amendment_review"),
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
                "amendment_reviews_used": state.amendment_reviews_used + 1,
                **_blocked(
                    f"The amendment review could not complete: {exc}. Keep "
                    "the amendment with `resume` or discard it with `retry`."
                    f"\n\n{brief}"
                ),
            }
        raw = done.get("verdict")
        if not candidate_current(state):
            return {
                **clear_candidate(),
                "agent_runs": state.agent_runs + 1,
                "amendment_reviews_used": state.amendment_reviews_used + 1,
                "route": "verify_green",
            }
        verdict = AmendmentVerdict.model_validate(raw) if raw else None
        update: dict[str, Any] = {
            "agent_runs": state.agent_runs + 1,
            "amendment_reviews_used": state.amendment_reviews_used + 1,
            "amendment_review": verdict,
        }
        if verdict is None:
            return {
                **update,
                **_blocked(
                    "The amendment review returned no verdict. Keep the "
                    "amendment with `resume` or discard it with `retry`."
                    f"\n\n{brief}"
                ),
            }
        if not verdict.approved:
            return {
                **update,
                **reject_amendment(state, [verdict.summary, *verdict.reasons]),
            }
        cases = ", ".join(sorted({a.case_id for a in state.amendments}))
        return {
            **update,
            **accept_tests(state, f"amend {cases or 'tests'}"),
            "route": "verify_green",
        }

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
                rt.driver.test_targets(state.task.test_files, worktree),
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
        "verify_amendment": (
            verify_amendment,
            Activity("🧪", "Verifying test amendment"),
        ),
        "review_amendment": (
            review_amendment,
            Activity("🔎", "Reviewing test amendment"),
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
            "verify_amendment",
            HUMAN_BLOCKER_GATE,
        ],
    )
    graph.add_conditional_edges(
        "verify_amendment",
        by_route,
        ["review_amendment", "verify_green", "phase_green", HUMAN_BLOCKER_GATE],
    )
    graph.add_conditional_edges(
        "review_amendment",
        by_route,
        ["verify_green", "phase_green", HUMAN_BLOCKER_GATE],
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
            "verify_red",
            "verify_green",
            "verify_amendment",
            "review_amendment",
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
