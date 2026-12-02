"""Re-planning after execution started, without discarding finished work.

A builder can only write the files its task owns, so a defect in the plan
itself (an interface that cannot express a criterion, a file nobody owns)
blocks the task for good. Re-planning sends the architect back with the
reason, then compares the revised plan with the superseded one task by task:

- A finished task whose specification is unchanged, and whose dependencies
  are all kept too, is *kept*: its accepted commit is replayed onto the new
  setup branch and re-verified without an agent.
- Every other task is rebuilt. Its previous attempt is archived on a
  `superseded` branch and shown to the builder as a starting point.

A specification covers what the builder is held to: the files it owns and
tests, its criteria, signatures and mocks, the contracts of its modules, its
approved test plan and its dependencies. Prose (title, description) is left
out so a reworded but otherwise identical task is not rebuilt.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from faberflow import git
from faberflow.state import (
    ArchitecturePlan,
    ReplanRequest,
    TechnicalTask,
    TestPlan,
)
from faberflow.worktree import WorktreeManager

SUPERSEDED_SEGMENT = "superseded"
_SPEC_EXCLUDE = {"title", "description"}


def superseded_branch(
    session_id: str, name: str, replan: int, prefix: str
) -> str:
    """Archive ref for a worktree's branch when plan `replan` supersedes it."""
    return f"{prefix}/{session_id}/{SUPERSEDED_SEGMENT}/r{replan}/{name}"


def _digest(payload: object) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def _owned_contracts(
    plan: ArchitecturePlan, task: TechnicalTask
) -> list[dict[str, object]]:
    owned = set(task.mutates_modules)
    claimed = {m for t in plan.tasks for m in t.mutates_modules}
    # A contract no task owns is part of every task's environment.
    return sorted(
        (
            c.model_dump(mode="json")
            for c in plan.contracts
            if c.module_path in owned or c.module_path not in claimed
        ),
        key=lambda c: str(c["module_path"]),
    )


def task_spec_digest(plan: ArchitecturePlan, task_id: str) -> str:
    """Digest of what a task's builder is held to, without its test plan."""
    task = next(t for t in plan.tasks if t.task_id == task_id)
    spec = task.model_dump(mode="json", exclude=_SPEC_EXCLUDE)
    return _digest({"task": spec, "contracts": _owned_contracts(plan, task)})


def _test_plan_digest(plans: list[TestPlan], task_id: str) -> str | None:
    found = next((p for p in plans if p.task_id == task_id), None)
    return _digest(found.model_dump(mode="json")) if found else None


def reuse_test_plans(
    old_plan: ArchitecturePlan,
    old_tests: list[TestPlan],
    new_plan: ArchitecturePlan,
    new_tests: list[TestPlan],
) -> list[TestPlan]:
    """Keep the approved test plan of every task whose spec did not change.

    The test planner is not deterministic: re-planning every task would make
    an untouched task look changed and throw its finished work away.
    """
    old_ids = {t.task_id for t in old_plan.tasks}
    old_by_task = {p.task_id: p for p in old_tests}
    reused: list[TestPlan] = []
    for candidate in new_tests:
        task_id = candidate.task_id
        previous = old_by_task.get(task_id)
        if (
            previous is not None
            and task_id in old_ids
            and any(t.task_id == task_id for t in new_plan.tasks)
            and task_spec_digest(old_plan, task_id)
            == task_spec_digest(new_plan, task_id)
        ):
            reused.append(previous)
        else:
            reused.append(candidate)
    return reused


def kept_tasks(
    old_plan: ArchitecturePlan,
    old_tests: list[TestPlan],
    new_plan: ArchitecturePlan,
    new_tests: list[TestPlan],
    carry_commits: dict[str, str],
) -> dict[str, str]:
    """task_id -> accepted commit for the tasks the revised plan keeps.

    Plan validation orders dependencies first, so one pass suffices.
    """
    old_ids = {t.task_id for t in old_plan.tasks}
    kept: dict[str, str] = {}
    for task in new_plan.tasks:
        task_id = task.task_id
        commit = carry_commits.get(task_id)
        if not commit or task_id not in old_ids:
            continue
        old_task = next(t for t in old_plan.tasks if t.task_id == task_id)
        if sorted(old_task.depends_on) != sorted(task.depends_on):
            continue
        if not all(dep in kept for dep in task.depends_on):
            continue
        if task_spec_digest(old_plan, task_id) != task_spec_digest(
            new_plan, task_id
        ):
            continue
        old_cases = _test_plan_digest(old_tests, task_id)
        if old_cases is None or old_cases != _test_plan_digest(
            new_tests, task_id
        ):
            continue
        kept[task_id] = commit
    return kept


def archive_worktree(
    manager: WorktreeManager,
    repo: Path,
    worktree: Path,
    branch: str,
    archive: str,
    message: str,
) -> str:
    """Commit any work in `worktree`, drop it and move `branch` to `archive`.

    Returns the archived head, or "" when there was nothing to archive.
    Idempotent: a replay after a crash finds the archive and returns it.
    """
    if worktree.is_dir() and worktree.resolve() in manager.registered():
        if git.merge_in_progress(worktree):
            git.run_git(worktree, "merge", "--abort")
        changed = git.changed_paths(worktree)
        if changed:
            git.commit_all(worktree, message, paths=changed)
    manager.remove(worktree)
    has_branch = bool(git.run_git(repo, "branch", "--list", branch).strip())
    has_archive = bool(git.run_git(repo, "branch", "--list", archive).strip())
    if has_branch and has_archive:
        # Archives are numbered per re-plan, so this is not a replay: refuse
        # rather than drop either branch's commits.
        raise RuntimeError(
            f"both {branch} and its archive {archive} exist; inspect them "
            "and delete the one you do not need, then run again"
        )
    if has_branch:
        git.run_git(repo, "branch", "-m", branch, archive)
    elif not has_archive:
        return ""
    return git.resolve_commit(repo, archive)


def replan_feedback(
    request: ReplanRequest, plan: ArchitecturePlan, kept_hint: list[str]
) -> str:
    """Why the architect revises the plan, in terms it can act on."""
    task = next((t for t in plan.tasks if t.task_id == request.task_id), None)
    owned = ", ".join(task.mutates_modules) if task else "-"
    lines = [
        "The approved plan is being revised after execution started: task "
        f"`{request.task_id}` (owns {owned}) cannot be completed as planned.",
        "",
        "Reason reported for the blocked task:",
        request.reason.strip() or "(no reason recorded)",
    ]
    if request.feedback.strip():
        lines += ["", "Human guidance:", request.feedback.strip()]
    lines += [
        "",
        "Revise the previous plan (attached) to remove this blocker: change "
        "the contracts, file ownership, dependencies or criteria that cause "
        "it, and make sure every task that consumes a changed contract "
        "depends on the task that owns it. Keep every other task, contract "
        "and acceptance criterion exactly as it was (same task_id, files, "
        "signatures and wording): an unchanged task keeps its finished work, "
        "a changed one is rebuilt.",
    ]
    if kept_hint:
        lines.append(
            "Finished tasks that can be kept if left unchanged: "
            + ", ".join(f"`{t}`" for t in kept_hint)
            + "."
        )
    return "\n".join(lines)


PRIOR_ATTEMPT_NOTE = (
    "The plan was revised after this task's previous attempt, so you start "
    "from a fresh worktree built on the revised contracts. The files of that "
    "attempt are shown below: reuse what still matches the revised task, "
    "contracts and test plan, and change what does not. Never restore a "
    "contract declaration from them; the stubs on disk are authoritative."
)


def prior_attempt_text(
    repo: Path, commit: str, task: TechnicalTask, budget_chars: int
) -> str:
    """The superseded attempt's files of `task`, within a character budget."""
    parts: list[str] = []
    used = 0
    for rel in [*task.test_files, *task.mutates_modules]:
        content = git.file_at(repo, commit, rel)
        if content is None:
            continue
        block = f"### `{rel}`\n```\n{content}\n```"
        if used + len(block) > budget_chars:
            parts.append(f"### `{rel}`\n(omitted: over the context budget)")
            continue
        used += len(block)
        parts.append(block)
    if not parts:
        return ""
    return PRIOR_ATTEMPT_NOTE + "\n\n" + "\n\n".join(parts)
