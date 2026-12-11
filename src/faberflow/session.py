"""Session-level operations for CLI commands: resume, status, gc, reset."""

from __future__ import annotations

import contextvars
import json
import shutil
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import StateSnapshot

from faberflow import git, operations
from faberflow.audit import AuditLog
from faberflow.graph import (
    GATE_BLOCKED_TASKS,
    HUMAN_BLOCKER_GATE,
    Graphs,
    Runtime,
    master_config,
    thread_config,
)
from faberflow.paths import (
    REPAIR_WORKTREE_PREFIX,
    ProjectPaths,
    parse_task_thread_id,
    repair_branch,
    task_branch,
    task_thread_id,
)
from faberflow.persistence import list_thread_ids
from faberflow.roadmap import (
    FeatureProgress,
    Roadmap,
    RoadmapError,
    feature_progress,
    load_roadmap,
)
from faberflow.scratchpad import Scratchpad
from faberflow.state import (
    HumanDecision,
    MasterPhase,
    MasterState,
    RecoveryKind,
    ReplanRequest,
    TaskRecovery,
    TaskStatus,
    TDDTaskState,
)
from faberflow.worktree import WorktreeDir, WorktreeManager


class SessionError(RuntimeError):
    pass


@dataclass(frozen=True)
class BlockedTask:
    task_id: str
    thread_id: str
    node: str
    is_interrupt: bool
    reason: str
    retries: str
    recovery: RecoveryKind | None = None

    @property
    def actions(self) -> list[str]:
        base = self._base_actions()
        if self.is_interrupt and self.recovery not in _NO_BASE_SYNC:
            base.insert(base.index("abort"), "sync-base")
        return base

    def _base_actions(self) -> list[str]:
        if not self.is_interrupt:
            return ["retry", "abort"]
        if self.recovery in (
            RecoveryKind.INFRA,
            RecoveryKind.HALTED,
            RecoveryKind.DEPENDENCY_MERGE,
        ):
            return ["resume", "abort"]
        if self.recovery in (
            RecoveryKind.UNCERTAIN_OPERATION,
            RecoveryKind.PROVIDER_REJECTED,
        ):
            return ["retry", "abort"]
        if self.recovery in REPLANNABLE:
            return ["resume", "retry", "replan", "abort"]
        return ["resume", "retry", "abort"]


# No base fix can help before the task has a start commit (dependency setup),
# an infrastructure pause only re-verifies, and an interrupted or rejected
# agent run leaves the worktree uncertain.
_NO_BASE_SYNC = (
    RecoveryKind.INFRA,
    RecoveryKind.HALTED,
    RecoveryKind.DEPENDENCY_MERGE,
    RecoveryKind.UNCERTAIN_OPERATION,
    RecoveryKind.PROVIDER_REJECTED,
)

# Blockers the plan may have caused, so revising it can remove them: the
# builder's own roadblock reports, and checks that exhausted the retries
# (an out-of-scope file, a test the task cannot make pass), which carry no
# recovery kind.
REPLANNABLE = (
    RecoveryKind.PLAN_ROADBLOCK,
    RecoveryKind.ENVIRONMENT_ROADBLOCK,
    None,
)


def scratchpad_text(graphs: Graphs, blocked: BlockedTask) -> str:
    """What the builder wrote down about a blocked task, if anything."""
    parsed = parse_task_thread_id(blocked.thread_id)
    if parsed is None:
        return ""
    path = graphs.runtime.paths.task_scratchpad(*parsed)
    return Scratchpad(path).render() if path.is_file() else ""


def _error_of(snapshot: StateSnapshot) -> str:
    return next(
        (str(t.error) for t in snapshot.tasks if getattr(t, "error", None)), ""
    )


def master_snapshot(graphs: Graphs, session_id: str) -> StateSnapshot:
    return graphs.master.get_state(master_config(session_id))


def _synchronize_halts(graphs: Graphs, session_id: str) -> None:
    """Restore unresolved infrastructure pauses into this process's runtime."""
    snapshot = master_snapshot(graphs, session_id)
    if not snapshot.values:
        return
    state = MasterState.model_validate(snapshot.values)
    task_reasons: dict[str, str] = {}
    for task_id in state.tasks:
        child = graphs.task.get_state(
            thread_config(task_thread_id(session_id, task_id))
        )
        values: dict[str, Any] = child.values or {}
        recovery = values.get("recovery")
        if not child.next or not recovery:
            continue
        parsed = TaskRecovery.model_validate(recovery)
        if parsed.kind is RecoveryKind.INFRA:
            task_reasons[task_id] = (
                values.get("blocker_reason") or _error_of(child) or "paused"
            )
    graphs.runtime.halts.replace_task_reasons(session_id, task_reasons)


def list_blocked_tasks(
    graphs: Graphs, saver: SqliteSaver, session_id: str
) -> list[BlockedTask]:
    """Child threads `session:task:*` paused on an interrupt or failed node."""
    _synchronize_halts(graphs, session_id)
    blocked: list[BlockedTask] = []
    for thread_id in list_thread_ids(saver, f"{session_id}:task:"):
        parsed = parse_task_thread_id(thread_id)
        if parsed is None or parsed[0] != session_id:
            continue
        snapshot = graphs.task.get_state(thread_config(thread_id))
        if not snapshot.next:
            continue
        values: dict[str, Any] = snapshot.values
        node = snapshot.next[0]
        is_interrupt = node == HUMAN_BLOCKER_GATE and not _error_of(snapshot)
        recovery = values.get("recovery")
        blocked.append(
            BlockedTask(
                task_id=parsed[1],
                thread_id=thread_id,
                node=node,
                is_interrupt=is_interrupt,
                reason=values.get("blocker_reason")
                or _error_of(snapshot)
                or "paused",
                retries=(
                    f"build={values.get('build_retries', 0)} "
                    f"review={values.get('reviews_used', 0)}"
                ),
                recovery=(
                    TaskRecovery.model_validate(recovery).kind
                    if recovery
                    else None
                ),
            )
        )
    return blocked


def resume_task(
    graphs: Graphs, blocked: BlockedTask, decision: HumanDecision
) -> StateSnapshot:
    """Apply the human decision to the child thread and continue it isolated."""
    _synchronize_halts(graphs, blocked.thread_id.split(":task:", 1)[0])
    config = thread_config(blocked.thread_id)
    if blocked.is_interrupt:
        graphs.task.update_state(config, {"human_decision": decision})
    elif decision.action == "abort":
        graphs.task.update_state(
            config,
            {"status": TaskStatus.FAILED, "summary": "Aborted by human"},
            as_node="finalize",
        )
        snapshot = graphs.task.get_state(config)
        _synchronize_halts(graphs, blocked.thread_id.split(":task:", 1)[0])
        return snapshot
    contextvars.Context().run(graphs.task.invoke, None, config)
    snapshot = graphs.task.get_state(config)
    _synchronize_halts(graphs, blocked.thread_id.split(":task:", 1)[0])
    return snapshot


def apply_gate_decision(
    graphs: Graphs, session_id: str, field: str, decision: HumanDecision
) -> None:
    graphs.master.update_state(master_config(session_id), {field: decision})


def _last_roadblock(rt: Runtime, session_id: str, task_id: str) -> str:
    """The builder's most recent roadblock report for a task, if any.

    Read from the audit log: a resume clears the scratchpad's report, but a
    later re-plan still needs to know why the plan could not be built.
    """
    path = AuditLog(rt.paths.session_logs(session_id)).task_path(task_id)
    if not path.is_file():
        return ""
    found = ""
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if event.get("event") == "roadblock" and event.get("details"):
            found = str(event["details"])
            if event.get("attempts"):
                found += f"\nTried: {event['attempts']}"
    return found


def request_replan(
    graphs: Graphs, blocked: BlockedTask, feedback: str = ""
) -> None:
    """Ask the master to revise the plan; it acts on its next continue.

    Only the blocked-tasks gate can re-plan: there every agent has stopped,
    so archiving the worktrees cannot race a running builder.
    """
    session_id = blocked.thread_id.split(":task:", 1)[0]
    snapshot = master_snapshot(graphs, session_id)
    if tuple(snapshot.next) != (GATE_BLOCKED_TASKS,):
        where = snapshot.next[0] if snapshot.next else "finished"
        raise SessionError(
            f"session {session_id!r} is at {where!r}; the plan can only be "
            "revised while TDD execution is blocked"
        )
    reason = blocked.reason
    parsed = parse_task_thread_id(blocked.thread_id)
    if parsed is not None:
        # The gate's reason may be a later symptom (a scope check after a
        # human edit); the builder's own report says why the plan fails.
        noted = _last_roadblock(graphs.runtime, *parsed)
        if noted and noted not in reason:
            reason = (
                f"{reason}\n\nThe builder's last roadblock report:\n{noted}"
            )
    graphs.master.update_state(
        master_config(session_id),
        {
            "replan_request": ReplanRequest(
                task_id=blocked.task_id,
                reason=reason,
                feedback=feedback,
            )
        },
    )


@dataclass(frozen=True)
class BaseSync:
    """What syncing the base branch did to one blocked task."""

    task_id: str
    outcome: str  # "synced" | "current" | "failed"
    detail: str = ""


def syncable_tasks(
    graphs: Graphs, saver: SqliteSaver, session_id: str
) -> list[BlockedTask]:
    """Blocked tasks that can take base-branch fixes: paused at the gate."""
    return [
        b
        for b in list_blocked_tasks(graphs, saver, session_id)
        if b.is_interrupt
    ]


def sync_base(
    rt: Runtime,
    graphs: Graphs,
    saver: SqliteSaver,
    session_id: str,
    task_ids: list[str] | None = None,
) -> list[BaseSync]:
    """Merge the base branch's current commit into blocked task branches.

    `task_ids=None` syncs every eligible task. Nothing is verified or
    approved here: the user still resumes or retries each task, and it goes
    through `verify_task` and review as usual.
    """
    snapshot = master_snapshot(graphs, session_id)
    if not snapshot.values:
        raise SessionError(f"session {session_id!r} not found")
    if tuple(snapshot.next) != (GATE_BLOCKED_TASKS,):
        where = snapshot.next[0] if snapshot.next else "finished"
        raise SessionError(
            f"session {session_id!r} is at {where!r}; the base branch can "
            "only be synced while TDD execution is blocked"
        )
    eligible = {b.task_id: b for b in syncable_tasks(graphs, saver, session_id)}
    if task_ids is None:
        targets = sorted(eligible)
    else:
        unknown = [t for t in task_ids if t not in eligible]
        if unknown:
            raise SessionError(
                f"not paused at the blocker gate: {', '.join(unknown)}"
            )
        targets = list(dict.fromkeys(task_ids))
    base_ref = rt.config.git.base_branch
    base = git.resolve_commit(rt.paths.root, base_ref)
    return [
        _sync_task(rt, graphs, eligible[t], base_ref, base) for t in targets
    ]


def _sync_task(
    rt: Runtime,
    graphs: Graphs,
    blocked: BlockedTask,
    base_ref: str,
    base: str,
) -> BaseSync:
    config = thread_config(blocked.thread_id)
    state = TDDTaskState.model_validate(graphs.task.get_state(config).values)
    task_id = state.task.task_id
    worktree = Path(state.worktree_path)
    log = rt.audit(state.session_id)
    if not state.start_commit:
        return BaseSync(task_id, "failed", "the task has no start commit yet")
    if git.is_ancestor(worktree, base, state.start_commit):
        return BaseSync(task_id, "current", f"already contains {base[:12]}")
    if git.merge_in_progress(worktree):
        return BaseSync(
            task_id, "failed", "a merge is in progress in the task worktree"
        )
    # The scope and interface checks diff against `start_commit`, so the
    # fix must become part of the start, not of the builder's candidate:
    # merge base into the old start, then that merge into the task branch.
    operation = f"{state.session_id}:{task_id}:sync_base:{base}"
    try:
        start = git.detached_merge(
            worktree,
            state.start_commit,
            base,
            git.with_operation(
                f"merge({base_ref}): start of {task_id} at {base[:12]}",
                operation,
            ),
        )
        git.merge_branch(
            worktree,
            start,
            f"merge({base_ref}): sync {task_id} with {base[:12]}",
            owned_paths=state.task.locked_paths,
        )
    except git.GitError as exc:
        log.task(
            task_id, "base_sync", base=base, outcome="failed", error=str(exc)
        )
        return BaseSync(task_id, "failed", str(exc))
    graphs.task.update_state(config, {"start_commit": start})
    log.task(
        task_id,
        "base_sync",
        base=base,
        outcome="synced",
        previous_start=state.start_commit,
        start=start,
        head=git.head_commit(worktree),
    )
    return BaseSync(task_id, "synced", f"merged {base_ref} at {base[:12]}")


def continue_master(graphs: Graphs, session_id: str) -> StateSnapshot:
    _synchronize_halts(graphs, session_id)
    graphs.master.invoke(None, master_config(session_id))
    _synchronize_halts(graphs, session_id)
    return master_snapshot(graphs, session_id)


def start_master(
    graphs: Graphs, session_id: str, objective: str
) -> StateSnapshot:
    graphs.master.invoke(
        MasterState(session_id=session_id, objective=objective),
        master_config(session_id),
    )
    return master_snapshot(graphs, session_id)


@dataclass(frozen=True)
class SessionSummary:
    session_id: str
    current: bool
    phase: MasterPhase
    active_node: str
    completed_tasks: int
    total_tasks: int
    blocked_tasks: int
    objective: str


def list_sessions(
    paths: ProjectPaths, graphs: Graphs, saver: SqliteSaver
) -> list[SessionSummary]:
    """Checkpointed master sessions in `state.db`, ordered by session id."""
    current = paths.read_current_session()
    sessions: list[SessionSummary] = []
    for thread_id in list_thread_ids(saver):
        if parse_task_thread_id(thread_id) is not None:
            continue
        snapshot = master_snapshot(graphs, thread_id)
        if not snapshot.values:
            continue
        state = MasterState.model_validate(snapshot.values)
        records = list(state.tasks.values())
        sessions.append(
            SessionSummary(
                session_id=thread_id,
                current=thread_id == current,
                phase=state.phase,
                active_node=snapshot.next[0] if snapshot.next else "(finished)",
                completed_tasks=sum(
                    r.status is TaskStatus.COMPLETED for r in records
                ),
                total_tasks=len(records),
                blocked_tasks=sum(
                    r.status is TaskStatus.BLOCKED for r in records
                ),
                objective=state.objective,
            )
        )
    return sessions


def roadmap_progress(
    rt: Runtime, graphs: Graphs, roadmap: Roadmap
) -> list[FeatureProgress]:
    """Feature statuses; merged = approved commit is on the base branch."""

    def state_of(session_id: str) -> MasterState | None:
        values = master_snapshot(graphs, session_id).values
        return MasterState.model_validate(values) if values else None

    return feature_progress(
        roadmap,
        state_of,
        lambda commit: git.is_ancestor(
            rt.paths.root, commit, rt.config.git.base_branch
        ),
    )


def is_roadmap_session(paths: ProjectPaths, session_id: str) -> bool:
    """Whether `session_id` belongs to a roadmap milestone.

    Checks every discovered roadmap file, so sessions of a milestone stored in
    a non-default `roadmap*.yaml` are reported the same way.
    """
    for roadmap_file in paths.roadmap_files:
        try:
            roadmap = load_roadmap(roadmap_file)
        except RoadmapError:
            continue
        if any(roadmap.session_id(f) == session_id for f in roadmap.features):
            return True
    master_log = paths.session_logs(session_id) / "master.jsonl"
    if master_log.is_file():
        try:
            text = master_log.read_text(encoding="utf-8")
        except OSError:
            return False
        if '"roadmap_feature_start"' in text:
            return True
    return False


def run_command_for(paths: ProjectPaths, session_id: str | None = None) -> str:
    """Return `faberflow roadmap run` or `faberflow run` for `session_id`."""
    is_roadmap = (
        is_roadmap_session(paths, session_id)
        if session_id is not None
        else bool(paths.roadmap_files)
    )
    return "faberflow roadmap run" if is_roadmap else "faberflow run"


# ----------------------------------------------------------------- gc


@dataclass(frozen=True)
class Orphan:
    worktree: WorktreeDir
    reason: str
    dirty: bool = False


def _thread_for(wt: WorktreeDir) -> tuple[str, bool]:
    # Task ids start alphanumerically; `_`-prefixed trees belong to the session
    # unless they are `_repair_<task_id>` disposable recovery worktrees.
    if wt.name.startswith(REPAIR_WORKTREE_PREFIX):
        return task_thread_id(
            wt.session_id, wt.name.removeprefix(REPAIR_WORKTREE_PREFIX)
        ), False
    if wt.name.startswith("_"):
        return wt.session_id, True
    return task_thread_id(wt.session_id, wt.name), False


def _parse_ts(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def find_orphans(rt: Runtime, graphs: Graphs) -> list[Orphan]:
    """Worktrees no active session owns (missing or finished threads).

    Worktrees of a session that is still running or paused are owned even if
    their own task thread already finished.
    """
    orphans: list[Orphan] = []
    registered = rt.worktrees.registered()
    for wt in rt.worktrees.list_dirs():
        dirty = rt.worktrees.is_dirty(wt.path)
        if wt.path.resolve() not in registered:
            orphans.append(
                Orphan(wt, "directory not registered as a git worktree", True)
            )
            continue
        session = master_snapshot(graphs, wt.session_id)
        if session.values and session.next:
            continue
        thread_id, is_master = _thread_for(wt)
        if session.values:
            orphans.append(Orphan(wt, "session finished", dirty))
        elif (
            is_master
            or not graphs.task.get_state(thread_config(thread_id)).values
        ):
            orphans.append(Orphan(wt, "no thread in state.db", dirty))
        else:
            orphans.append(Orphan(wt, "session missing", dirty))
    return orphans


def find_stale(
    rt: Runtime, graphs: Graphs, now: datetime | None = None
) -> list[Orphan]:
    """Owned worktrees idle past the threshold; reported, never purged."""
    now = now or datetime.now(UTC)
    stale_after = timedelta(hours=rt.limits.stale_worktree_hours)
    stale: list[Orphan] = []
    for wt in rt.worktrees.list_dirs():
        thread_id, is_master = _thread_for(wt)
        graph = graphs.master if is_master else graphs.task
        snapshot = graph.get_state(thread_config(thread_id))
        ts = _parse_ts(snapshot.created_at)
        if snapshot.next and ts is not None and now - ts > stale_after:
            when = ts.isoformat(timespec="seconds")
            stale.append(Orphan(wt, f"idle since {when}"))
    return stale


def purge_orphans(
    rt: Runtime, orphans: list[Orphan], *, discard_dirty: bool = False
) -> list[Path]:
    """Remove orphaned worktrees; dirty ones only with `discard_dirty`."""
    removed: list[Path] = []
    for orphan in orphans:
        path = orphan.worktree.path
        if not discard_dirty and rt.worktrees.is_dirty(path):
            continue
        rt.worktrees.remove(path)
        removed.append(path)
        rt.audit(orphan.worktree.session_id).master(
            "worktree_purged",
            path=str(path),
            reason=orphan.reason,
            dirty=orphan.dirty,
        )
    rt.worktrees.prune()
    for session_dir in {o.worktree.path.parent for o in orphans}:
        if session_dir.is_dir() and not any(session_dir.iterdir()):
            session_dir.rmdir()
    return removed


# ----------------------------------------------------------------- reset


def archive_branch_name(
    repo: Path, prefix: str, session_id: str, name: str
) -> str:
    """Next free archive ref for a worktree about to be reset.

    Lives beside, not under, `{prefix}/`: session and project resets delete
    every branch below it, which would erase the very work being kept.
    """
    number = 1
    while True:
        candidate = f"{prefix}-archive/{session_id}/{name}/{number}"
        if not git.run_git(repo, "branch", "--list", candidate).strip():
            return candidate
        number += 1


def archive_work(
    manager: WorktreeManager,
    repo: Path,
    worktree: Path,
    branch: str | None,
    archive: str,
    message: str,
    *,
    always: bool,
) -> str | None:
    """Keep a worktree's work on `archive` before it is deleted.

    Uncommitted changes are committed first. A clean worktree is archived only
    with `always` (a task branch holds commits worth keeping); otherwise there
    is nothing to save. Returns `archive` when created. Any git error
    propagates so the caller deletes nothing.
    """
    usable = worktree.is_dir() and worktree.resolve() in manager.registered()
    committed = False
    if usable:
        if git.merge_in_progress(worktree):
            git.run_git(worktree, "merge", "--abort")
        changed = git.changed_paths(worktree)
        if changed:
            git.commit_all(worktree, message, paths=changed)
            committed = True
        head = git.run_git(worktree, "rev-parse", "HEAD").strip()
    elif branch and git.run_git(repo, "branch", "--list", branch).strip():
        head = git.resolve_commit(repo, branch)
    else:
        return None
    if not (committed or always):
        return None
    git.run_git(repo, "branch", archive, head)
    return archive


def _archive_dirty(
    manager: WorktreeManager,
    repo: Path,
    prefix: str,
    worktrees: list[WorktreeDir],
) -> list[str]:
    archived: list[str] = []
    for wt in worktrees:
        if not wt.path.is_dir() or not manager.is_dirty(wt.path):
            continue
        archive = archive_work(
            manager,
            repo,
            wt.path,
            None,
            archive_branch_name(repo, prefix, wt.session_id, wt.name),
            f"wip({wt.name}): kept before reset",
            always=False,
        )
        if archive:
            archived.append(archive)
    return archived


def reset_task_worktree(
    rt: Runtime,
    graphs: Graphs,
    saver: SqliteSaver,
    session_id: str,
    task_id: str,
) -> list[str]:
    """Discard the task's work and builder notes so it re-dispatches fresh.

    The work is first kept on archive branches, which are returned.
    """
    snapshot = master_snapshot(graphs, session_id)
    if not snapshot.values:
        raise SessionError(f"session {session_id!r} not found")
    state = MasterState.model_validate(snapshot.values)
    if tuple(snapshot.next) != (GATE_BLOCKED_TASKS,):
        where = snapshot.next[0] if snapshot.next else "finished"
        raise SessionError(
            f"session {session_id!r} is at {where!r}; "
            "tasks can only be reset while TDD execution is blocked"
        )
    record = state.tasks.get(task_id)
    if record is None:
        raise SessionError(
            f"task {task_id!r} is not part of session {session_id!r}"
        )
    if record.status is TaskStatus.COMPLETED:
        raise SessionError(f"task {task_id!r} already completed")
    prefix = rt.config.git.branch_prefix
    branch = task_branch(session_id, task_id, prefix)
    worktree = rt.paths.task_worktree(session_id, task_id)
    repair_path = rt.paths.repair_worktree(session_id, task_id)
    repair = repair_branch(session_id, task_id, prefix)
    dirty = rt.worktrees.is_dirty(worktree) if worktree.exists() else False
    archived = [
        archive
        for path, name, source in (
            (worktree, task_id, branch),
            (repair_path, f"{task_id}-repair", repair),
        )
        if (
            archive := archive_work(
                rt.worktrees,
                rt.paths.root,
                path,
                source,
                archive_branch_name(rt.paths.root, prefix, session_id, name),
                f"wip({task_id}): kept before reset",
                always=True,
            )
        )
    ]
    rt.audit(session_id).master(
        "task_reset",
        task_id=task_id,
        branch=branch,
        status=record.status,
        error=record.error,
        dirty=dirty,
        archived=archived,
    )
    rt.worktrees.remove(worktree, delete_branch=branch)
    rt.worktrees.remove(repair_path, delete_branch=repair)
    # A missing child thread makes the task eligible for redispatch. Clear
    # its active notes first so a restart cannot reuse discarded progress.
    notes = Scratchpad(rt.paths.task_scratchpad(session_id, task_id))
    notes.clear_roadblock()
    notes.path.unlink(missing_ok=True)
    saver.delete_thread(task_thread_id(session_id, task_id))
    rt.halts.clear(session_id, task_id)
    return archived


# ----------------------------------------------------------------- reset


@dataclass(frozen=True)
class ResetPlan:
    worktrees: list[WorktreeDir]
    branches: list[str]
    state_files: list[Path]
    logs: bool
    session_pointer: bool
    branch_prefix: str = "faberflow"

    @property
    def empty(self) -> bool:
        return not (
            self.worktrees
            or self.branches
            or self.state_files
            or self.logs
            or self.session_pointer
        )


def require_sandbox_state(paths: ProjectPaths) -> None:
    """`state.db` links into sandbox storage that only the sandbox reaches."""
    link = paths.state_db
    if link.is_symlink() and not link.resolve().parent.is_dir():
        raise SessionError(
            "state.db points to sandbox-local storage that is not reachable "
            "here; run this inside the workshop sandbox"
        )


def reset_plan(
    paths: ProjectPaths, branch_prefix: str, base_branch: str
) -> ResetPlan:
    """Everything a project reset would erase; the base branch is excluded."""
    db = paths.state_db.resolve()
    refs = git.run_git(
        paths.root,
        "for-each-ref",
        "--format=%(refname)",
        f"refs/heads/{branch_prefix}/",
    )
    branches = [ref.removeprefix("refs/heads/") for ref in refs.splitlines()]
    return ResetPlan(
        worktrees=WorktreeManager(paths).list_dirs(),
        branches=[name for name in branches if name != base_branch],
        state_files=[
            path
            for path in (
                db,
                db.with_name(db.name + "-wal"),
                db.with_name(db.name + "-shm"),
                operations.journal_path(paths.root),
            )
            if path.exists()
        ],
        logs=paths.logs_dir.exists(),
        session_pointer=paths.session_file.exists(),
        branch_prefix=branch_prefix,
    )


def reset_project(paths: ProjectPaths, plan: ResetPlan) -> list[str]:
    """Erase all sessions so the next run starts as on a fresh project.

    The caller holds the project lock. The config, roadmap, vendored wheel and
    the `state.db` link itself are kept. Uncommitted worktree changes are
    first kept on archive branches, which are returned.
    """
    manager = WorktreeManager(paths)
    archived = _archive_dirty(
        manager, paths.root, plan.branch_prefix, plan.worktrees
    )
    for wt in plan.worktrees:
        manager.remove(wt.path)
    manager.prune()
    if paths.worktrees_dir.exists():
        shutil.rmtree(paths.worktrees_dir)
    for branch in plan.branches:
        git.run_git(paths.root, "branch", "-D", branch)
    if paths.logs_dir.exists():
        shutil.rmtree(paths.logs_dir)
    paths.session_file.unlink(missing_ok=True)
    for path in plan.state_files:
        path.unlink(missing_ok=True)
    manager.prune()
    return archived


@dataclass(frozen=True)
class SessionResetPlan:
    session_id: str
    worktrees: list[WorktreeDir]
    branches: list[str]
    threads: list[str]
    operations: list[str]
    logs: bool
    session_pointer: bool
    branch_prefix: str = "faberflow"

    @property
    def empty(self) -> bool:
        return not (
            self.worktrees
            or self.branches
            or self.threads
            or self.operations
            or self.logs
            or self.session_pointer
        )


def session_reset_plan(
    paths: ProjectPaths,
    saver: SqliteSaver | None,
    session_id: str,
    branch_prefix: str,
    base_branch: str,
) -> SessionResetPlan:
    """Everything resetting one session would erase; base branch excluded."""
    refs = git.run_git(
        paths.root,
        "for-each-ref",
        "--format=%(refname)",
        f"refs/heads/{branch_prefix}/{session_id}/",
    )
    branches = [ref.removeprefix("refs/heads/") for ref in refs.splitlines()]
    threads: list[str] = []
    if saver is not None:
        master_threads = [
            t for t in list_thread_ids(saver, session_id) if t == session_id
        ]
        child_threads = [
            t
            for t in list_thread_ids(saver, f"{session_id}:task:")
            if (parsed := parse_task_thread_id(t)) is not None
            and parsed[0] == session_id
        ]
        threads = [*master_threads, *child_threads]
    return SessionResetPlan(
        session_id=session_id,
        worktrees=[
            wt
            for wt in WorktreeManager(paths).list_dirs()
            if wt.session_id == session_id
        ],
        branches=[name for name in branches if name != base_branch],
        threads=threads,
        operations=operations.list_prefix(paths.root, f"{session_id}:"),
        logs=paths.session_logs(session_id).exists(),
        session_pointer=paths.read_current_session() == session_id,
        branch_prefix=branch_prefix,
    )


def reset_session(
    paths: ProjectPaths,
    saver: SqliteSaver | None,
    plan: SessionResetPlan,
) -> list[str]:
    """Erase one session's worktrees, branches, checkpoints, ops and logs.

    Uncommitted worktree changes are first kept on archive branches, which
    are returned.
    """
    manager = WorktreeManager(paths)
    archived = _archive_dirty(
        manager, paths.root, plan.branch_prefix, plan.worktrees
    )
    for wt in plan.worktrees:
        manager.remove(wt.path)
    manager.prune()
    session_wt_dir = paths.session_worktrees(plan.session_id)
    if session_wt_dir.exists():
        shutil.rmtree(session_wt_dir)
    if paths.worktrees_dir.is_dir() and not any(paths.worktrees_dir.iterdir()):
        paths.worktrees_dir.rmdir()
    for branch in plan.branches:
        git.run_git(paths.root, "branch", "-D", branch)
    if saver is not None:
        for thread_id in plan.threads:
            saver.delete_thread(thread_id)
    operations.delete_prefix(paths.root, f"{plan.session_id}:")
    session_logs = paths.session_logs(plan.session_id)
    if session_logs.exists():
        shutil.rmtree(session_logs)
    if paths.logs_dir.is_dir() and not any(paths.logs_dir.iterdir()):
        paths.logs_dir.rmdir()
    if plan.session_pointer:
        paths.session_file.unlink(missing_ok=True)
    manager.prune()
    return archived
