from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from langgraph.checkpoint.sqlite import SqliteSaver

from faberflow.config import load_config
from faberflow.graph import (
    GATE_BLOCKED_TASKS,
    GATE_INTEGRATION,
    GATE_TASK_APPROVAL,
    HUMAN_BLOCKER_GATE,
    Runtime,
    build_graphs,
    thread_config,
)
from faberflow.paths import ProjectPaths, task_thread_id
from faberflow.persistence import open_checkpointer
from faberflow.session import (
    SessionError,
    apply_gate_decision,
    continue_master,
    list_blocked_tasks,
    master_snapshot,
    resume_task,
    start_master,
    sync_base,
)
from faberflow.state import HumanDecision, MasterState, TaskStatus
from tests.conftest import FakeSuite, git

SESSION = "proj-sync"


@pytest.fixture
def saver(project: ProjectPaths) -> Iterator[SqliteSaver]:
    with open_checkpointer(project.state_db) as s:
        yield s


@pytest.fixture
def runtime(project: ProjectPaths, fake_suite: FakeSuite) -> Runtime:
    config = load_config(project)
    config.limits.max_build_retries = 2
    return Runtime(project, config, fake_suite)  # type: ignore[arg-type]


def _blocked_mul(graphs, fake_suite: FakeSuite) -> None:
    fake_suite.roadblocks["t-mul"] = ("environment", "needs calc/helper.py")
    start_master(graphs, SESSION, "objective")
    assert tuple(master_snapshot(graphs, SESSION).next) == (GATE_TASK_APPROVAL,)
    apply_gate_decision(
        graphs, SESSION, "task_approval", HumanDecision(action="approve")
    )
    continue_master(graphs, SESSION)
    assert tuple(master_snapshot(graphs, SESSION).next) == (GATE_BLOCKED_TASKS,)


def _commit_on_main(root: Path, rel: str, content: str) -> str:
    (root / rel).write_text(content)
    git(root, "add", rel)
    git(root, "commit", "-q", "-m", f"fix: {rel}")
    return git(root, "rev-parse", "HEAD").strip()


def _task_values(graphs, task_id: str) -> dict:
    return graphs.task.get_state(
        thread_config(task_thread_id(SESSION, task_id))
    ).values


def test_sync_brings_a_base_fix_into_a_blocked_task(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    _blocked_mul(graphs, fake_suite)
    root = runtime.paths.root
    worktree = runtime.paths.task_worktree(SESSION, "t-mul")
    old_start = _task_values(graphs, "t-mul")["start_commit"]
    fix = _commit_on_main(root, "calc/helper.py", "HELP = 1\n")
    mul = worktree / "calc/mul.py"
    in_progress = mul.read_text() + "# builder work in progress\n"
    mul.write_text(in_progress)

    (result,) = sync_base(runtime, graphs, saver, SESSION, ["t-mul"])

    assert result.outcome == "synced"
    assert (worktree / "calc/helper.py").read_text() == "HELP = 1\n"
    assert mul.read_text() == in_progress
    start = _task_values(graphs, "t-mul")["start_commit"]
    assert start != old_start
    assert git(worktree, "merge-base", "--is-ancestor", fix, start) == ""
    assert git(worktree, "merge-base", "--is-ancestor", start, "HEAD") == ""
    # The base branch is read, never written.
    assert git(root, "rev-parse", "main").strip() == fix
    # Updating the paused thread does not move it past its gate.
    snapshot = graphs.task.get_state(
        thread_config(task_thread_id(SESSION, "t-mul"))
    )
    assert tuple(snapshot.next) == (HUMAN_BLOCKER_GATE,)

    # Syncing again is a no-op: the start already contains the base.
    (again,) = sync_base(runtime, graphs, saver, SESSION)
    assert again.outcome == "current"
    assert _task_values(graphs, "t-mul")["start_commit"] == start

    # The fix is part of the start, so the scope check does not flag it.
    (blocked,) = list_blocked_tasks(graphs, saver, SESSION)
    resume_task(graphs, blocked, HumanDecision(action="retry"))
    assert tuple(continue_master(graphs, SESSION).next) == (GATE_INTEGRATION,)
    state = MasterState.model_validate(master_snapshot(graphs, SESSION).values)
    assert state.tasks["t-mul"].status is TaskStatus.COMPLETED
    integration = Path(state.integration_path)
    assert (integration / "calc/helper.py").read_text() == "HELP = 1\n"


def test_sync_replays_to_the_same_commit(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    _blocked_mul(graphs, fake_suite)
    worktree = runtime.paths.task_worktree(SESSION, "t-mul")
    _commit_on_main(runtime.paths.root, "calc/helper.py", "HELP = 1\n")
    config = thread_config(task_thread_id(SESSION, "t-mul"))
    old_start = _task_values(graphs, "t-mul")["start_commit"]

    sync_base(runtime, graphs, saver, SESSION, ["t-mul"])
    head = git(worktree, "rev-parse", "HEAD").strip()
    start = _task_values(graphs, "t-mul")["start_commit"]
    # A crash before the state update: the merge is done, the start is not.
    graphs.task.update_state(config, {"start_commit": old_start})

    (replayed,) = sync_base(runtime, graphs, saver, SESSION, ["t-mul"])

    assert replayed.outcome == "synced"
    assert git(worktree, "rev-parse", "HEAD").strip() == head
    assert _task_values(graphs, "t-mul")["start_commit"] == start


def test_sync_stops_on_a_conflict_in_the_tasks_own_files(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    _blocked_mul(graphs, fake_suite)
    worktree = runtime.paths.task_worktree(SESSION, "t-mul")
    head = git(worktree, "rev-parse", "HEAD").strip()
    start = _task_values(graphs, "t-mul")["start_commit"]
    _commit_on_main(runtime.paths.root, "calc/mul.py", "MUL = 'base'\n")

    (result,) = sync_base(runtime, graphs, saver, SESSION)

    assert result.outcome == "failed" and "calc/mul.py" in result.detail
    assert git(worktree, "rev-parse", "HEAD").strip() == head
    assert not git(worktree, "status", "--porcelain")
    assert _task_values(graphs, "t-mul")["start_commit"] == start


def test_sync_refuses_tasks_that_are_not_paused(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    start_master(graphs, SESSION, "objective")
    with pytest.raises(SessionError, match="only be synced"):
        sync_base(runtime, graphs, saver, SESSION)
    apply_gate_decision(
        graphs, SESSION, "task_approval", HumanDecision(action="approve")
    )
    fake_suite.roadblocks["t-mul"] = ("environment", "needs a fix")
    continue_master(graphs, SESSION)
    with pytest.raises(SessionError, match="t-add"):
        sync_base(runtime, graphs, saver, SESSION, ["t-add"])
