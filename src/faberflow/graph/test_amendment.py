"""Helpers for verifying test amendments made during the Green turn.

An amendment is accepted only after deterministic checks (scope, structure,
plan coverage, the planned expected value) and a negative control: the
amended tests must still fail against the task's original stubs, so a test
cannot be amended into one that passes without the implementation.
"""

from __future__ import annotations

import difflib
import hashlib
from pathlib import Path

from faberflow import git
from faberflow.graph.runtime import Runtime
from faberflow.paths import repair_branch
from faberflow.state import TDDTaskState, TestAmendment, TestResult
from faberflow.tools import _atomic_write

MAX_DIFF_CHARS = 12_000


def test_files_digest(worktree: Path, test_files: list[str]) -> str:
    """Stable digest of the task's declared test files on disk."""
    digest = hashlib.sha256()
    for rel in sorted(test_files):
        path = worktree / rel
        digest.update(rel.encode("utf-8") + b"\0")
        if path.is_file():
            digest.update(path.read_bytes())
        else:
            digest.update(b"<missing>")
        digest.update(b"\0")
    return digest.hexdigest()


def tests_amended(state: TDDTaskState) -> bool:
    """The test files differ from the last accepted version."""
    if not state.accepted_test_digest:
        return False
    return state.accepted_test_digest != test_files_digest(
        Path(state.worktree_path), state.task.test_files
    )


def accepted_source(state: TDDTaskState, rel: str) -> str:
    commit = state.tests_commit or state.red_commit
    if not commit:
        return ""
    return git.file_at(Path(state.worktree_path), commit, rel) or ""


def current_source(state: TDDTaskState, rel: str) -> str:
    path = Path(state.worktree_path) / rel
    return path.read_text(encoding="utf-8") if path.is_file() else ""


def amended_files(state: TDDTaskState) -> list[str]:
    return [
        rel
        for rel in state.task.test_files
        if accepted_source(state, rel) != current_source(state, rel)
    ]


def restore_accepted_tests(state: TDDTaskState) -> list[str]:
    """Put the accepted tests back, discarding unreviewed amendments."""
    worktree = Path(state.worktree_path)
    restored = amended_files(state)
    for rel in restored:
        source = accepted_source(state, rel)
        if source:
            _atomic_write(worktree / rel, source)
        else:
            (worktree / rel).unlink(missing_ok=True)
    return restored


def amendment_diff(state: TDDTaskState) -> str:
    if state.amendment_candidate:
        return git.run_git(
            Path(state.worktree_path),
            "diff",
            "--no-ext-diff",
            "--no-textconv",
            state.tests_commit or state.red_commit,
            state.amendment_candidate,
            "--",
            *state.task.test_files,
        )
    patches: list[str] = []
    for rel in amended_files(state):
        patch = "\n".join(
            difflib.unified_diff(
                accepted_source(state, rel).splitlines(),
                current_source(state, rel).splitlines(),
                fromfile=f"a/{rel}",
                tofile=f"b/{rel}",
                lineterm="",
            )
        )
        if patch:
            patches.append(f"```diff\n{patch}\n```")
    return "\n\n".join(patches)


def describe_amendments(amendments: list[TestAmendment]) -> str:
    if not amendments:
        return "- (no `amend_test` call recorded)"
    return "\n".join(
        f"- `{a.case_id}` in `{a.filepath}`: {a.reason or '(no reason)'}"
        for a in amendments
    )


def review_brief(state: TDDTaskState, control: TestResult | None) -> str:
    sections = [
        "### Declared amendments\n" + describe_amendments(state.amendments),
        "### Test diff against the accepted tests\n"
        + (amendment_diff(state) or "(no diff)"),
    ]
    if state.test_plan:
        ids = {a.case_id for a in state.amendments}
        sections.append(
            "### Approved expectations\n"
            + "\n".join(
                f"- {c.case_id} ({c.criterion}): {c.then}; "
                f"expected: {c.expected or '(no literal)'}"
                for c in state.test_plan.cases
                if c.case_id in ids
            )
        )
    if state.control_evidence:
        sections.append("### Case control evidence\n" + state.control_evidence)
    if control is not None:
        sections.append(
            "### Negative control: amended tests against the original stubs\n"
            f"- outcome: `{control.outcome.value}`\n"
            f"```\n{control.output}\n```"
        )
    if state.latest_test_result is not None and control is None:
        sections.append(
            f"### Latest test run\n```\n{state.latest_test_result.output}\n```"
        )
    return "\n\n".join(sections)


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


def prepare_control_worktree(
    rt: Runtime, state: TDDTaskState, candidate: str
) -> Path:
    """A disposable worktree at the pre-Red stubs holding the amended tests."""
    cleanup_control_worktree(rt, state)
    path = control_worktree_path(rt, state)
    rt.worktrees.ensure(path, _control_branch(rt, state), state.start_commit)
    git.run_git(
        path,
        "restore",
        "--source",
        candidate,
        "--worktree",
        "--",
        *state.task.test_files,
    )
    return path
