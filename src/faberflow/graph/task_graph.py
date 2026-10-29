"""Per-task TDD subgraph: PhaseRed -> PhaseGreen -> PhaseRefactor."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from faberflow import git, operations
from faberflow.agents import AgentRun
from faberflow.agents.runner import OVERFLOW_NOTE, STALLED_NOTE
from faberflow.audit import Activity, AuditHook
from faberflow.contracts import interface_violations
from faberflow.drivers import ASTParseError
from faberflow.graph.runtime import Runtime, agent_audit_hook, logged_task_node
from faberflow.harness import (
    GuardedResult,
    RedVerdict,
    evaluate_red,
    failure_signature,
    foreign_stubs,
    run_guarded,
)
from faberflow.policy import AccessPolicy
from faberflow.state import (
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
)

HUMAN_BLOCKER_GATE = "human_blocker_gate"
MAX_CACHED_FILE_CHARS = 20_000
AGENT_FOR: dict[str, TaskAgentNode] = {
    "verify_red": "phase_red",
    "verify_green": "phase_green",
    "verify_refactor": "phase_refactor",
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
        defect = done.get("test_defect")
        return {
            "agent_runs": state.agent_runs + 1,
            "summary": done["summary"],
            "last_outcome": RunOutcome(done["outcome"]),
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
            git.commit_all(
                worktree,
                git.with_operation(
                    f"test({state.task.task_id}): red phase",
                    operation_id(state, "verify_red"),
                ),
                paths=changed,
            )
            cache = cache_test_files(worktree, state.task.test_files)
            return {
                "route": "phase_green",
                "phase": TDDPhase.GREEN,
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
        # A reported defect is a diagnosis, not a failed attempt: block with it
        # before spending retry budget or guessing at the cause.
        if state.test_defect is not None:
            defect = state.test_defect
            return {
                "green_retries": retries,
                "latest_test_result": result,
                **_blocked(
                    f"PhaseGreen reports that the test is wrong: "
                    f"{defect.test_id}\n"
                    f"expected: {defect.expected or '(not given)'}\n"
                    f"actual: {defect.actual or '(not given)'}\n"
                    f"why: {defect.why or '(not given)'}\n\n"
                    "Fix the test or the task's acceptance criteria, then "
                    f"resume.\n{result.output}"
                ),
            }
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
        if no_edit_attempts >= MAX_NO_EDIT_ATTEMPTS:
            # Two very different failures look identical from the outside:
            # the agent never reached the writing step (it burned its tool
            # budget exploring, so the stubs are still untouched), or it
            # edited and the tests still disagree. Only the second one means
            # the tests are suspect; saying so for the first sends the human
            # to inspect tests that were never the problem.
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
            else:
                reason = (
                    f"PhaseGreen edited nothing in {no_edit_attempts} "
                    "consecutive attempts while the tests kept failing. It "
                    "cannot satisfy the tests by changing the owned modules, "
                    "so the tests and the implementation probably disagree."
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
            HUMAN_BLOCKER_GATE,
        ],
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
