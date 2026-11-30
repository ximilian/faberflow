"""Evidence the reviewer reads about a finished task.

The builder writes tests and code in one run, so nothing forces its tests to
fail first. The stub control runs the final tests against the task's original
stubs and reports which tagged executions passed or failed. This informs the
reviewer: a plan may legitimately describe behaviour that already exists.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from faberflow import git
from faberflow.audit import AuditHook
from faberflow.graph.runtime import Runtime
from faberflow.harness import (
    GuardedResult,
    TestExecutor,
    run_guarded,
)
from faberflow.paths import repair_branch, resolve_in_root
from faberflow.state import TDDTaskState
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


def baseline_test_sources(state: TDDTaskState) -> dict[str, str]:
    return {
        rel: git.file_at(Path(state.worktree_path), state.start_commit, rel)
        or ""
        for rel in state.task.test_files
    }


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
    """Run the final tests once and attribute named results to planned cases."""
    try:
        control = prepare_control_worktree(rt, state)
        guarded = run_guarded(
            runner,
            control,
            rt.driver.test_targets(state.task.test_files, control),
            audit,
            observe_tests=rt.driver.test_profile,
        )
    finally:
        cleanup_control_worktree(rt, state)
    result = guarded.result
    if guarded.pause() is not None:
        return StubControl(guarded, "")
    lines = [f"Run against the original stubs: `{result.outcome.value}`."]
    plan = state.test_plan
    if plan is None:
        return StubControl(guarded, "\n".join(lines))
    tests = tagged_tests(
        rt.driver, test_sources(state), baseline_test_sources(state)
    )
    # A runner may name only the function, even when different parameter
    # rows have different case tags. Do not assign one row's failure to all.
    ids = Counter(
        rt.driver.case_test_id(rel, name, case_id)
        for case_id, units in tests.items()
        for rel, name, _unit in units
    )
    for case in plan.cases:
        found = tests.get(case.case_id, [])
        if not found:
            lines.append(f"- {case.case_id}: no tagged test")
            continue
        for rel, name, _unit in found:
            test_id = rt.driver.case_test_id(rel, name, case.case_id)
            passed = test_id in guarded.observed.passed
            failed = test_id in guarded.observed.failed
            if ids[test_id] > 1:
                verdict = "not observed separately (shared runner ID)"
            elif passed and failed:
                verdict = "had both passing and failing executions on the stubs"
            elif failed:
                verdict = "failed on the stubs"
            elif passed:
                verdict = "PASSED on the stubs (observed execution)"
            else:
                verdict = "not observed (no named pass or failure)"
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
        notes = expectation_notes(
            rt.driver, sources, state.test_plan, baseline_test_sources(state)
        )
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
