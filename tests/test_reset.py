from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from faberflow import operations
from faberflow.cli import app
from faberflow.config import load_config
from faberflow.paths import ProjectPaths
from faberflow.session import (
    SessionError,
    require_sandbox_state,
    reset_plan,
    reset_project,
)
from faberflow.worktree import WorktreeManager
from tests.conftest import git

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
    assert "fresh" in result.output
    assert not project.worktrees_dir.exists()
    assert "faberflow/s1/tasks/t1" not in _branches(project)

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
