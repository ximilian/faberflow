from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from faberflow import operations
from faberflow.cli import app
from faberflow.config import load_config
from faberflow.graph import Runtime, build_graphs, master_config, thread_config
from faberflow.paths import ProjectPaths
from faberflow.persistence import list_thread_ids, open_checkpointer
from faberflow.session import (
    SessionError,
    list_sessions,
    require_sandbox_state,
    reset_plan,
    reset_project,
    reset_session,
    session_reset_plan,
    start_master,
)
from faberflow.state import MasterPhase, TDDTaskState, TechnicalTask
from faberflow.worktree import WorktreeManager
from tests.conftest import FakeSuite, git

runner = CliRunner()


def _seed_session(project: ProjectPaths) -> None:
    path = project.task_worktree("s1", "t1")
    WorktreeManager(project).ensure(path, "faberflow/s1/tasks/t1", "HEAD")
    project.state_db.parent.mkdir(parents=True, exist_ok=True)
    project.state_db.write_bytes(b"db")
    (project.state_db.parent / "state.db-wal").write_bytes(b"wal")
    operations.record(project.root, "s1:business_analyst:0", {"summary": "ok"})
    project.logs_dir.mkdir(parents=True, exist_ok=True)
    (project.logs_dir / "run.log").write_text("entry\n")
    project.write_current_session("s1")


def _branches(project: ProjectPaths) -> list[str]:
    return git(project.root, "branch", "--format=%(refname:short)").split()


def test_reset_is_a_noop_on_a_fresh_project(project: ProjectPaths) -> None:
    config = load_config(project)
    plan = reset_plan(project, config.git.branch_prefix, config.git.base_branch)
    assert plan.empty


def test_reset_erases_sessions_and_keeps_project_setup(
    project: ProjectPaths,
) -> None:
    _seed_session(project)
    config = load_config(project)
    plan = reset_plan(project, config.git.branch_prefix, config.git.base_branch)
    assert not plan.empty
    assert plan.branches == ["faberflow/s1/tasks/t1"]

    reset_project(project, plan)

    assert not project.task_worktree("s1", "t1").exists()
    assert not project.worktrees_dir.exists()
    assert not project.logs_dir.exists()
    assert not project.state_db.exists()
    assert not (project.state_db.parent / "state.db-wal").exists()
    assert not operations.journal_path(project.root).exists()
    assert operations.completed(project.root, "s1:business_analyst:0") is None
    assert not project.session_file.exists()
    assert "faberflow/s1/tasks/t1" not in _branches(project)
    assert config.git.base_branch in _branches(project)
    assert project.config_file.exists()
    assert reset_plan(
        project, config.git.branch_prefix, config.git.base_branch
    ).empty


def test_reset_cli_erases_state_and_reports_when_done(
    project: ProjectPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed_session(project)
    monkeypatch.chdir(project.root)

    result = runner.invoke(app, ["reset", "--yes"])
    assert result.exit_code == 0, result.output
    assert "The next `faberflow run` starts fresh." in result.output
    assert not project.worktrees_dir.exists()
    assert "faberflow/s1/tasks/t1" not in _branches(project)

    _seed_session(project)
    project.roadmap_file.write_text("milestone_id: m\n")
    with_roadmap = runner.invoke(app, ["reset", "--yes"])
    assert with_roadmap.exit_code == 0, with_roadmap.output
    assert (
        "The next `faberflow roadmap run` starts fresh." in with_roadmap.output
    )

    again = runner.invoke(app, ["reset", "--yes"])
    assert again.exit_code == 0, again.output
    assert "Nothing to reset." in again.output


def test_reset_refuses_when_sandbox_state_is_unreachable(
    project: ProjectPaths, tmp_path: Path
) -> None:
    project.state_db.symlink_to(tmp_path / "missing" / "state.db")
    with pytest.raises(SessionError, match="inside the workshop sandbox"):
        require_sandbox_state(project)


def test_reset_keeps_the_state_link_when_storage_is_reachable(
    project: ProjectPaths, tmp_path: Path
) -> None:
    target = tmp_path / "sandbox-state"
    target.mkdir()
    project.state_db.symlink_to(target / "state.db")
    require_sandbox_state(project)
    (target / "state.db").write_bytes(b"db")
    config = load_config(project)
    plan = reset_plan(project, config.git.branch_prefix, config.git.base_branch)
    assert plan.state_files == [(target / "state.db").resolve()]
    reset_project(project, plan)
    assert project.state_db.is_symlink()
    assert not (target / "state.db").exists()


def _seed_checkpointed_session(
    project: ProjectPaths,
    fake_suite: FakeSuite,
    session_id: str,
) -> None:
    config = load_config(project)
    with open_checkpointer(project.state_db) as saver:
        rt = Runtime(
            project,
            config,
            fake_suite,  # type: ignore[arg-type]
        )
        graphs = build_graphs(rt, saver)
        start_master(graphs, session_id, f"objective {session_id}")
        wt = project.task_worktree(session_id, "t1")
        branch = f"{config.git.branch_prefix}/{session_id}/tasks/t1"
        WorktreeManager(project).ensure(wt, branch, "HEAD")
        task = TechnicalTask(
            task_id="t1",
            title="Task 1",
            description="desc",
            mutates_modules=["src/mod.py"],
            test_files=["tests/test_mod.py"],
        )
        graphs.task.update_state(
            thread_config(f"{session_id}:task:t1"),
            TDDTaskState(
                session_id=session_id,
                task=task,
                worktree_path=str(wt),
                branch=branch,
            ).model_dump(),
        )


def test_reset_session_erases_only_target_session_and_keeps_others(
    project: ProjectPaths, fake_suite: FakeSuite
) -> None:
    _seed_checkpointed_session(project, fake_suite, "s1")
    _seed_checkpointed_session(project, fake_suite, "s10")
    project.write_current_session("s1")
    config = load_config(project)

    with open_checkpointer(project.state_db) as saver:
        plan = session_reset_plan(
            project,
            saver,
            "s1",
            config.git.branch_prefix,
            config.git.base_branch,
        )
        assert not plan.empty
        assert [wt.session_id for wt in plan.worktrees] == ["s1"]
        assert plan.branches == ["faberflow/s1/tasks/t1"]
        assert sorted(plan.threads) == ["s1", "s1:task:t1"]
        assert all(op.startswith("s1:") for op in plan.operations)
        assert plan.logs is True
        assert plan.session_pointer is True

        reset_session(project, saver, plan)

        rt = Runtime(
            project,
            config,
            fake_suite,  # type: ignore[arg-type]
        )
        graphs = build_graphs(rt, saver)
        remaining_threads = list_thread_ids(saver)
        assert "s1" not in remaining_threads
        assert "s1:task:t1" not in remaining_threads
        assert "s10" in remaining_threads
        assert "s10:task:t1" in remaining_threads
        assert graphs.master.get_state(master_config("s1")).values == {}
        assert graphs.master.get_state(master_config("s10")).values != {}

    assert not project.session_worktrees("s1").exists()
    assert project.task_worktree("s10", "t1").exists()
    assert "faberflow/s1/tasks/t1" not in _branches(project)
    assert "faberflow/s10/tasks/t1" in _branches(project)
    assert operations.list_prefix(project.root, "s1:") == []
    assert operations.list_prefix(project.root, "s10:") != []
    assert not project.session_logs("s1").exists()
    assert project.session_logs("s10").exists()
    assert not project.session_file.exists()


def test_reset_session_preserves_session_pointer_of_another_session(
    project: ProjectPaths,
    fake_suite: FakeSuite,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _seed_checkpointed_session(project, fake_suite, "s1")
    _seed_checkpointed_session(project, fake_suite, "s2")
    project.write_current_session("s2")
    monkeypatch.chdir(project.root)

    result = runner.invoke(app, ["reset", "-s", "s1", "--yes"])
    assert result.exit_code == 0, result.output
    assert "Session s1 erased." in result.output
    assert project.read_current_session() == "s2"
    assert not project.session_worktrees("s1").exists()
    assert project.session_worktrees("s2").exists()

    again = runner.invoke(app, ["reset", "-s", "s1", "--yes"])
    assert again.exit_code == 0, again.output
    assert "Nothing to reset for session 's1'." in again.output


def test_reset_session_removes_empty_parent_dirs_when_last_session(
    project: ProjectPaths,
    fake_suite: FakeSuite,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _seed_checkpointed_session(project, fake_suite, "s1")
    monkeypatch.chdir(project.root)

    result = runner.invoke(app, ["reset", "--session", "s1", "--yes"])
    assert result.exit_code == 0, result.output
    assert not project.worktrees_dir.exists()
    assert not project.logs_dir.exists()
    assert not operations.journal_path(project.root).exists()
    assert project.state_db.exists()


def test_reset_session_rejects_invalid_session_id(
    project: ProjectPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(project.root)
    result = runner.invoke(app, ["reset", "-s", "../bad", "--yes"])
    assert result.exit_code == 1
    assert "Invalid session id" in result.output


def test_sessions_command_lists_sessions_and_marks_current(
    project: ProjectPaths,
    fake_suite: FakeSuite,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(project.root)
    empty = runner.invoke(app, ["sessions"])
    assert empty.exit_code == 0, empty.output
    assert "No sessions found." in empty.output

    _seed_checkpointed_session(project, fake_suite, "s1")
    _seed_checkpointed_session(project, fake_suite, "s2")
    project.write_current_session("s2")

    config = load_config(project)
    with open_checkpointer(project.state_db) as saver:
        rt = Runtime(
            project,
            config,
            fake_suite,  # type: ignore[arg-type]
        )
        graphs = build_graphs(rt, saver)
        summaries = list_sessions(project, graphs, saver)
        assert [s.session_id for s in summaries] == ["s1", "s2"]
        assert [s.current for s in summaries] == [False, True]
        assert all(s.phase is MasterPhase.AWAITING_APPROVAL for s in summaries)
        assert all(
            s.active_node == "gate_human_task_approval" for s in summaries
        )

    listed = runner.invoke(app, ["sessions"])
    assert listed.exit_code == 0, listed.output
    assert "s1" in listed.output
    assert "s2 *" in listed.output
    assert "objective s1" in listed.output
    assert "objective s2" in listed.output
    assert "awaiting_approval" in listed.output


def _dirty_seeded_session(project: ProjectPaths) -> Path:
    _seed_session(project)
    worktree = project.task_worktree("s1", "t1")
    (worktree / "wip.txt").write_text("half done")
    return worktree


def test_project_reset_keeps_uncommitted_work_on_an_archive_branch(
    project: ProjectPaths,
) -> None:
    _dirty_seeded_session(project)
    config = load_config(project)
    plan = reset_plan(project, config.git.branch_prefix, config.git.base_branch)

    archived = reset_project(project, plan)

    assert archived == ["faberflow-archive/s1/t1/1"]
    assert not project.worktrees_dir.exists()
    assert "faberflow/s1/tasks/t1" not in _branches(project)
    assert git(project.root, "show", f"{archived[0]}:wip.txt") == "half done"
    # A later reset must not erase the archive it created earlier.
    assert reset_plan(
        project, config.git.branch_prefix, config.git.base_branch
    ).empty


def test_project_reset_archives_nothing_for_clean_worktrees(
    project: ProjectPaths,
) -> None:
    _seed_session(project)
    config = load_config(project)
    plan = reset_plan(project, config.git.branch_prefix, config.git.base_branch)

    assert reset_project(project, plan) == []
    assert not [b for b in _branches(project) if "archive" in b]


def test_session_reset_archives_dirty_work_with_distinct_names(
    project: ProjectPaths,
) -> None:
    config = load_config(project)
    for expected in (1, 2):
        worktree = _dirty_seeded_session(project)
        assert worktree.is_dir()
        plan = session_reset_plan(
            project,
            None,
            "s1",
            config.git.branch_prefix,
            config.git.base_branch,
        )
        assert reset_session(project, None, plan) == [
            f"faberflow-archive/s1/t1/{expected}"
        ]
    assert {
        "faberflow-archive/s1/t1/1",
        "faberflow-archive/s1/t1/2",
    } <= set(_branches(project))


def test_failed_archive_deletes_nothing(
    project: ProjectPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    worktree = _dirty_seeded_session(project)
    config = load_config(project)
    plan = reset_plan(project, config.git.branch_prefix, config.git.base_branch)

    def boom(*_a: object, **_k: object) -> str | None:
        raise RuntimeError("archive failed")

    monkeypatch.setattr("faberflow.session.archive_work", boom)
    with pytest.raises(RuntimeError, match="archive failed"):
        reset_project(project, plan)
    assert (worktree / "wip.txt").read_text() == "half done"
    assert project.state_db.exists()
    assert "faberflow/s1/tasks/t1" in _branches(project)


def test_reset_cli_reports_the_archive_branch(
    project: ProjectPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    _dirty_seeded_session(project)
    monkeypatch.chdir(project.root)

    result = runner.invoke(app, ["reset", "--yes"])

    assert result.exit_code == 0, result.output
    assert "faberflow-archive/s1/t1/1" in result.output
