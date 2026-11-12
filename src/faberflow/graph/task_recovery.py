"""Bounded failure diagnosis and opt-in test-only repair orchestration."""

from __future__ import annotations

import difflib
import hashlib
import json
from dataclasses import replace
from pathlib import Path

from faberflow import git
from faberflow.config import TestDefectMode
from faberflow.graph.runtime import Runtime
from faberflow.harness import TestRunner, failed_test_ids
from faberflow.paths import repair_branch
from faberflow.state import (
    FailureCategory,
    FailureDiagnosis,
    TaskRecoveryBudget,
    TDDTaskState,
    TestOutcome,
    TestResult,
)
from faberflow.tools import _atomic_write

HUMAN_BLOCKER_GATE = "human_blocker_gate"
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


def tree_snapshot_digest(snapshot: git.TreeSnapshot) -> str:
    """Deterministic fingerprint of a worktree's HEAD, index and files."""
    payload = {
        "head": snapshot.head,
        "index": dict(sorted(snapshot.index.items())),
        "files": dict(sorted(snapshot.files.items())),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()


def compute_incident_id(state: TDDTaskState, result: TestResult) -> str:
    """Bind diagnosis/repair provenance to task criteria, tests and failure."""
    worktree = Path(state.worktree_path)
    criteria_json = json.dumps(state.task.acceptance_criteria, sort_keys=True)
    tests_digest = state.accepted_test_digest or test_files_digest(
        worktree, state.task.test_files
    )
    owned_digest = hashlib.sha256()
    for rel in sorted(state.task.mutates_modules):
        path = worktree / rel
        owned_digest.update(rel.encode("utf-8") + b"\0")
        if path.is_file():
            owned_digest.update(path.read_bytes())
    payload = "\n".join(
        [
            state.task.task_id,
            hashlib.sha256(criteria_json.encode("utf-8")).hexdigest()[:16],
            tests_digest[:16],
            owned_digest.hexdigest()[:16],
            state.failure_signature or result.outcome.value,
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def can_review_failure(
    rt: Runtime, state: TDDTaskState, result: TestResult
) -> bool:
    """Whether an independent read-only failure review may run now."""
    if result.outcome in (
        TestOutcome.INFRA_ERROR,
        TestOutcome.TIMEOUT,
        TestOutcome.OUTPUT_LIMIT,
        TestOutcome.NO_TESTS,
    ):
        return False
    rec_cfg = rt.config.recovery
    budget = state.recovery_budget
    if budget.review_calls_used >= rec_cfg.max_review_calls:
        return False
    return budget.active_seconds_used < rec_cfg.max_active_seconds


def can_attempt_test_repair(
    rt: Runtime,
    state: TDDTaskState,
    diagnosis: FailureDiagnosis,
) -> tuple[bool, str]:
    """Whether automatic bounded test repair is authorized and safe to start."""
    rec_cfg = rt.config.recovery
    if rec_cfg.test_defects is not TestDefectMode.AUTOMATIC:
        return (
            False,
            "automatic test repair is not enabled "
            "(recovery.test_defects=diagnose_only)",
        )
    if diagnosis.category is not FailureCategory.SUSPECTED_TEST_DEFECT:
        return (
            False,
            f"diagnosis category is {diagnosis.category.value}, "
            "not suspected_test_defect",
        )
    budget = state.recovery_budget
    if budget.repair_attempts_used >= rec_cfg.max_repair_attempts:
        return False, "task test-repair attempt allowance is exhausted"
    if budget.review_calls_used >= rec_cfg.max_review_calls:
        return (
            False,
            "no reviewer allowance remains for independent candidate review",
        )
    if budget.active_seconds_used >= rec_cfg.max_active_seconds:
        return False, "automatic recovery active time budget is exhausted"
    if not state.start_commit:
        return False, "missing baseline start_commit provenance"
    worktree = Path(state.worktree_path)
    try:
        git.resolve_commit(worktree, state.start_commit)
    except git.GitError:
        return False, f"start_commit {state.start_commit} is not resolvable"
    approved = approved_repair_files(state, diagnosis)
    if not approved:
        return (
            False,
            "diagnosis did not identify any writable declared task test_files",
        )
    return True, ""


def approved_repair_files(
    state: TDDTaskState, diagnosis: FailureDiagnosis
) -> list[str]:
    """Controller-trusted intersection of declared test_files and diagnosis."""
    declared = set(state.task.test_files)
    affected = set(diagnosis.affected_files) & declared
    if affected:
        return sorted(affected)
    if len(state.task.test_files) == 1:
        return list(state.task.test_files)
    return []


def format_diagnosis_blocker(
    state: TDDTaskState,
    diagnosis: FailureDiagnosis | None,
    fallback_reason: str,
    note: str = "",
) -> str:
    """Actionable human blocker message combining observations and diagnosis."""
    parts = [fallback_reason.strip()]
    if diagnosis is not None:
        lines = [
            f"Independent failure review ({diagnosis.category.value}): "
            f"{diagnosis.summary}"
        ]
        if diagnosis.affected_files:
            lines.append(
                "Affected files: " + ", ".join(diagnosis.affected_files)
            )
        if diagnosis.evidence:
            lines.append("Evidence: " + "; ".join(diagnosis.evidence[:3]))
        if diagnosis.proposed_action:
            lines.append(f"Recommended action: {diagnosis.proposed_action}")
        parts.append("\n".join(lines))
    if note:
        parts.append(note.strip())
    if state.latest_test_result is not None:
        parts.append(f"Last failure:\n{state.latest_test_result.output}")
    return "\n\n".join(p for p in parts if p)


def build_failure_evidence_brief(rt: Runtime, state: TDDTaskState) -> str:
    """Assemble bounded, read-only failure context for the reviewer."""
    worktree = Path(state.worktree_path)
    sections: list[str] = []
    if state.last_execution is not None:
        ex = state.last_execution
        sections.append(
            "### Latest agent execution summary\n"
            f"- stop_cause: `{ex.stop_cause.value}`\n"
            f"- turns: {ex.turns}, tool_calls: {ex.executed_tool_calls} "
            f"(reads={ex.read_calls}, searches={ex.search_calls}, "
            f"suppressed={ex.suppressed_calls}, "
            f"effective_writes={ex.effective_writes})\n"
            f"- elapsed_seconds: {ex.elapsed_seconds}s"
        )
    if state.test_defect is not None:
        d = state.test_defect
        sections.append(
            "### PhaseGreen reported test defect\n"
            f"- test_id: `{d.test_id}`\n"
            f"- expected: `{d.expected}`\n"
            f"- actual: `{d.actual}`\n"
            f"- why: {d.why}"
        )
    if state.start_commit:
        try:
            diff = git.run_git(
                worktree,
                "diff",
                state.start_commit,
                "--",
                *state.task.mutates_modules,
                check=False,
            )
        except OSError:
            diff = ""
        if diff.strip():
            sections.append(
                "### Current owned module diff vs baseline\n"
                f"```diff\n{diff[:MAX_DIFF_CHARS]}\n```"
            )
    for rel in state.task.test_files:
        content = state.file_cache.get(rel)
        if not content and (worktree / rel).is_file():
            content = (worktree / rel).read_text(encoding="utf-8")[:12_000]
        if content:
            sections.append(f"### Test file `{rel}`\n```\n{content}\n```")
    if state.latest_test_result is not None:
        res = state.latest_test_result
        failed = sorted(failed_test_ids(res, rt.driver.test_profile))
        sections.append(
            "### Latest verification failure\n"
            f"- outcome: `{res.outcome.value}`\n"
            f"- failed_tests: {', '.join(failed) or '(unknown)'}\n"
            f"```\n{res.output}\n```"
        )
    return "\n\n".join(sections)


def recovery_worktree_path(rt: Runtime, state: TDDTaskState) -> Path:
    return rt.paths.repair_worktree(state.session_id, state.task.task_id)


def recovery_branch_name(rt: Runtime, state: TDDTaskState) -> str:
    return repair_branch(
        state.session_id, state.task.task_id, rt.config.git.branch_prefix
    )


def cleanup_recovery_worktree(rt: Runtime, state: TDDTaskState) -> None:
    path = recovery_worktree_path(rt, state)
    branch = recovery_branch_name(rt, state)
    rt.worktrees.remove(path, delete_branch=branch)


def prepare_recovery_worktree(
    rt: Runtime, state: TDDTaskState, base_commit: str
) -> Path:
    """Create a fresh disposable worktree at `base_commit` with task tests."""
    cleanup_recovery_worktree(rt, state)
    path = recovery_worktree_path(rt, state)
    branch = recovery_branch_name(rt, state)
    rt.worktrees.ensure(path, branch, base_commit)
    live = Path(state.worktree_path)
    for rel in state.task.test_files:
        src = live / rel
        dst = path / rel
        if src.is_file():
            _atomic_write(dst, src.read_text(encoding="utf-8"))
    return path


def copy_owned_modules(
    src_worktree: Path, dst_worktree: Path, modules: list[str]
) -> None:
    """Copy current implementation of owned modules into `dst_worktree`."""
    for rel in modules:
        src = src_worktree / rel
        dst = dst_worktree / rel
        if src.is_file():
            _atomic_write(dst, src.read_text(encoding="utf-8"))
        elif dst.is_file():
            dst.unlink()


def restore_baseline_modules(
    worktree: Path, base_commit: str, modules: list[str]
) -> None:
    """Reset owned modules in `worktree` back to `base_commit`."""
    for rel in modules:
        baseline = git.file_at(worktree, base_commit, rel)
        target = worktree / rel
        if baseline is None:
            target.unlink(missing_ok=True)
        else:
            _atomic_write(target, baseline)


def _read_text(path: Path) -> str | None:
    return path.read_text(encoding="utf-8") if path.is_file() else None


def validate_candidate_tests(
    rt: Runtime,
    live_worktree: Path,
    candidate_worktree: Path,
    approved_files: list[str],
    declared_test_files: list[str],
) -> tuple[dict[str, str], list[str]]:
    """Verify candidate test edits respect scope, syntax and test inventory."""
    changed = git.changed_paths(candidate_worktree)
    declared = set(declared_test_files)
    allowed = set(approved_files) & declared
    unexpected = sorted(set(changed) - declared)
    # The candidate starts from the pre-Red commit with every declared test
    # file copied in, so git status flags them all; compare content instead.
    unapproved = sorted(
        rel
        for rel in declared - allowed
        if _read_text(live_worktree / rel)
        != _read_text(candidate_worktree / rel)
    )
    violations: list[str] = []
    if unexpected:
        violations.append(
            "candidate modified non-test file(s): " + ", ".join(unexpected)
        )
    if unapproved:
        violations.append(
            "candidate modified unapproved test file(s): "
            + ", ".join(unapproved)
        )
    updated_contents: dict[str, str] = {}
    modified_approved: list[str] = []
    for rel in sorted(allowed):
        before_path = live_worktree / rel
        after_path = candidate_worktree / rel
        if not after_path.is_file():
            violations.append(f"candidate deleted test file {rel}")
            continue
        before_text = (
            before_path.read_text(encoding="utf-8")
            if before_path.is_file()
            else ""
        )
        after_text = after_path.read_text(encoding="utf-8")
        updated_contents[rel] = after_text
        if after_text != before_text:
            modified_approved.append(rel)
            try:
                violations.extend(
                    rt.driver.test_repair_violations(
                        before_text, after_text, rel
                    )
                )
            except Exception as exc:
                violations.append(f"{rel}: {exc}")
    if not modified_approved:
        violations.append(
            "test_repair made no content changes to the approved test files"
        )
    return updated_contents, violations


def build_candidate_review_brief(
    live_worktree: Path,
    candidate_worktree: Path,
    approved_files: list[str],
    red_result: TestResult,
    green_runs: list[TestResult],
) -> str:
    """Format the test diff and negative/positive verification results."""
    diffs: list[str] = []
    for rel in approved_files:
        before = (
            (live_worktree / rel).read_text(encoding="utf-8").splitlines()
            if (live_worktree / rel).is_file()
            else []
        )
        after = (
            (candidate_worktree / rel).read_text(encoding="utf-8").splitlines()
            if (candidate_worktree / rel).is_file()
            else []
        )
        patch = "\n".join(
            difflib.unified_diff(
                before,
                after,
                fromfile=f"a/{rel}",
                tofile=f"b/{rel}",
                lineterm="",
            )
        )
        if patch:
            diffs.append(f"### Diff for `{rel}`\n```diff\n{patch}\n```")
    green_summary = "\n".join(
        f"- Run {idx + 1}: outcome=`{res.outcome.value}`, "
        f"exit_code={res.exit_code}"
        for idx, res in enumerate(green_runs)
    )
    latest_green = green_runs[-1].output if green_runs else ""
    return (
        "\n\n".join(diffs)
        + "\n\n### Negative-control check against pre-Green baseline\n"
        + f"- outcome: `{red_result.outcome.value}`\n"
        + f"```\n{red_result.output}\n```\n\n"
        + "### Verification against current implementation\n"
        + f"{green_summary}\n"
        + (f"```\n{latest_green}\n```" if latest_green else "")
    )


def bounded_test_runner(
    rt: Runtime, budget: TaskRecoveryBudget
) -> tuple[TestRunner | None, float]:
    """Build a TestRunner clamped to remaining automatic recovery time."""
    remaining = (
        rt.config.recovery.max_active_seconds - budget.active_seconds_used
    )
    if remaining <= 0:
        return None, 0.0
    base = rt.test_runner()
    timeout = max(1, min(base.timeout_seconds, int(remaining) or 1))
    return replace(base, timeout_seconds=timeout), remaining
