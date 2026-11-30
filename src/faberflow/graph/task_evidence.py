"""Evidence the reviewer reads about a finished task.

The builder writes tests and code in one run, so nothing forces its tests to
fail first. The stub control restores that guarantee after the fact: the
final tests are run against the task's original stubs, and a case that does
not fail there passes without the implementation. It is evidence for the
reviewer, not a gate, because a plan may legitimately describe behaviour that
already exists.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from faberflow import git
from faberflow.audit import AuditHook
from faberflow.graph.runtime import Runtime
from faberflow.harness import (
    GuardedResult,
    TestExecutor,
    failed_test_ids,
    run_guarded,
)
from faberflow.paths import repair_branch, resolve_in_root
from faberflow.state import TDDTaskState, TestOutcome
from faberflow.test_cases import expectation_notes, tagged_tests
from faberflow.tools import _atomic_write

MAX_DIFF_CHARS = 12_000


def test_sources(state: TDDTaskState) -> dict[str, str]:
    """The task's test files as they are on disk."""
    worktree = Path(state.worktree_path)
    return {
        rel: resolve_in_root(worktree, rel, write=True).read_text(
            encoding="utf-8"
        )
        for rel in state.task.test_files
    }


def control_worktree_path(rt: Runtime, state: TDDTaskState) -> Path:
    return rt.paths.repair_worktree(state.session_id, state.task.task_id)


def _control_branch(rt: Runtime, state: TDDTaskState) -> str:
    return repair_branch(
        state.session_id, state.task.task_id, rt.config.git.branch_prefix
    )


def cleanup_control_worktree(rt: Runtime, state: TDDTaskState) -> None:
    rt.worktrees.remove(
        control_worktree_path(rt, state),
        delete_branch=_control_branch(rt, state),
    )


def prepare_control_worktree(rt: Runtime, state: TDDTaskState) -> Path:
    """A disposable worktree at the pre-build stubs holding the final tests."""
    cleanup_control_worktree(rt, state)
    path = rt.worktrees.ensure(
        control_worktree_path(rt, state),
        _control_branch(rt, state),
        state.start_commit,
    )
    for rel, source in test_sources(state).items():
        _atomic_write(resolve_in_root(path, rel, write=True), source)
    return path


@dataclass(frozen=True)
class StubControl:
    guarded: GuardedResult
    evidence: str


def run_stub_control(
    rt: Runtime,
    state: TDDTaskState,
    runner: TestExecutor,
    audit: AuditHook | None = None,
) -> StubControl:
    """Run the final tests against the original stubs, case by case."""
    try:
        control = prepare_control_worktree(rt, state)
        guarded = run_guarded(
            runner,
            control,
            rt.driver.test_targets(state.task.test_files, control),
            audit,
        )
    finally:
        cleanup_control_worktree(rt, state)
    result = guarded.result
    if guarded.pause() is not None:
        return StubControl(guarded, "")
    if result.outcome is TestOutcome.PASSED:
        failing: frozenset[str] = frozenset()
    else:
        failing = failed_test_ids(result, rt.driver.test_profile)
    lines = [f"Run against the original stubs: `{result.outcome.value}`."]
    plan = state.test_plan
    if plan is None:
        return StubControl(guarded, "\n".join(lines))
    tests = tagged_tests(rt.driver, test_sources(state))
    for case in plan.cases:
        found = tests.get(case.case_id, [])
        if not found:
            lines.append(f"- {case.case_id}: no tagged test")
            continue
        for rel, name, _unit in found:
            _targets, test_id = rt.driver.case_control(
                rel, name, case.case_id, control
            )
            if test_id in failing:
                verdict = "failed on the stubs"
            elif result.outcome is TestOutcome.PASSED or failing:
                verdict = (
                    "PASSED on the stubs (checks nothing without the code)"
                )
            else:
                verdict = (
                    f"no per-test result (run ended `{result.outcome.value}`)"
                )
            lines.append(f"- {case.case_id}: {rel}::{name} {verdict}")
    return StubControl(guarded, "\n".join(lines))


def task_diff(state: TDDTaskState) -> str:
    """What the builder changed since the task's interface was fixed."""
    if not state.start_commit:
        return ""
    diff = git.run_git(
        Path(state.worktree_path),
        "diff",
        "--no-ext-diff",
        "--no-textconv",
        state.start_commit,
        state.build_commit,
        "--",
        *sorted(state.task.locked_paths),
    )
    if len(diff) > MAX_DIFF_CHARS:
        return (
            diff[:MAX_DIFF_CHARS]
            + "\n[diff truncated; read the files for the rest]"
        )
    return diff


def review_brief(rt: Runtime, state: TDDTaskState) -> str:
    """The deterministic evidence a reviewer judges a finished task by."""
    sources = {
        rel: git.run_git(
            Path(state.worktree_path), "show", f"{state.build_commit}:{rel}"
        )
        for rel in state.task.test_files
    }
    sections = [
        f"Verified commit: `{state.build_commit}`",
        "### Diff since the task started\n```diff\n"
        + (task_diff(state) or "(no diff)")
        + "\n```",
    ]
    if state.control_evidence:
        sections.append("### Stub control\n" + state.control_evidence)
    if state.test_plan is not None:
        notes = expectation_notes(rt.driver, sources, state.test_plan)
        if notes:
            sections.append("### Planned expected values\n" + "\n".join(notes))
    quality: list[str] = []
    for rel, source in sources.items():
        try:
            quality.extend(rt.driver.test_quality_notes(source, rel))
        except SyntaxError, ValueError:
            continue
    if quality:
        sections.append(
            "### Test quality notes\n" + "\n".join(f"- {n}" for n in quality)
        )
    if state.latest_test_result is not None:
        sections.append(
            f"### Latest test run\n```\n{state.latest_test_result.output}\n```"
        )
    return "\n\n".join(sections)
