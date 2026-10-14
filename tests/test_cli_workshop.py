from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

import pytest
import typer.main
from rich.console import Console
from typer.testing import CliRunner

from faberflow.cli import app
from faberflow.config import load_config
from faberflow.docs import extract_mermaid, render_document
from faberflow.paths import ProjectPaths
from faberflow.scaffold import ScaffoldError, library_names
from faberflow.session import BlockedTask
from faberflow.state import RecoveryKind
from faberflow.workshop import (
    WorkshopClient,
    WorkshopError,
    activate_sandbox_venv,
    bootstrap,
    preflight_orphan_check,
    project_state_slug,
)
from faberflow.worktree import WorktreeManager, WorktreeSafetyError
from tests.conftest import git, script_architect

runner = CliRunner()


def test_init_scaffolds_everything(
    git_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(git_repo)
    result = runner.invoke(app, ["init", "--name", "demo"])
    assert result.exit_code == 0, result.output
    paths = ProjectPaths(git_repo)
    config = load_config(paths)
    assert config.project_name == "demo" and config.language.name == "python"
    assert paths.style_file.is_file() and paths.architecture_doc.is_file()
    assert "# demo" in paths.readme.read_text()
    assert len(list(paths.prompts_dir.glob("*.md"))) == 8
    gitignore = (git_repo / ".gitignore").read_text()
    assert (
        ".faberflow/state.db*" in gitignore
        and ".faberflow/worktrees/" in gitignore
    )

    again = runner.invoke(app, ["init"])
    assert "exists" in again.output
    assert (git_repo / ".gitignore").read_text() == gitignore


def test_init_detects_go(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "go.mod").write_text("module x\n")
    monkeypatch.chdir(tmp_path)
    assert runner.invoke(app, ["init"]).exit_code == 0
    config = load_config(ProjectPaths(tmp_path))
    assert (
        config.language.name == "go"
        and "go test" in config.language.test_command
    )
    assert "go" in config.sandbox.sdks


def test_init_creates_a_uv_library(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["init", "--name", "Tui Jira"])
    assert result.exit_code == 0, result.output
    pyproject = (tmp_path / "pyproject.toml").read_text()
    assert 'name = "tui-jira"' in pyproject
    assert 'requires-python = ">=3.14"' in pyproject
    assert 'pythonpath = ["src"]' in pyproject
    package = tmp_path / "src" / "tui_jira"
    assert (package / "__init__.py").is_file()
    assert (package / "py.typed").is_file()
    assert (
        "import tui_jira"
        in (tmp_path / "tests" / "test_package.py").read_text()
    )
    gitignore = (tmp_path / ".gitignore").read_text().splitlines()
    assert ".venv/" in gitignore and ".faberflow/worktrees/" in gitignore
    assert result.output.count(".gitignore") == 1


def test_init_no_lib_and_existing_pyproject(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    assert runner.invoke(app, ["init", "--no-lib"]).exit_code == 0
    assert not (tmp_path / "pyproject.toml").exists()
    assert not (tmp_path / "src").exists()

    (tmp_path / "pyproject.toml").write_text("# mine\n")
    result = runner.invoke(app, ["init", "--force"])
    assert result.exit_code == 0, result.output
    assert (tmp_path / "pyproject.toml").read_text() == "# mine\n"
    assert not (tmp_path / "src").exists()


def test_init_go_has_no_library(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "go.mod").write_text("module x\n")
    monkeypatch.chdir(tmp_path)
    assert runner.invoke(app, ["init"]).exit_code == 0
    assert not (tmp_path / "pyproject.toml").exists()


def test_init_rejects_unusable_package_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["init", "--name", "1st"])
    assert result.exit_code == 2
    assert not (tmp_path / ".faberflow").exists()


@pytest.mark.parametrize(
    ("name", "dist", "module"),
    [
        ("tui-jira", "tui-jira", "tui_jira"),
        ("My App!", "my-app", "my_app"),
        ("__x__", "x", "x"),
    ],
)
def test_library_names(name: str, dist: str, module: str) -> None:
    names = library_names(name)
    assert (names.dist_name, names.module_name) == (dist, module)


@pytest.mark.parametrize("name", ["", "---", "1st", "class"])
def test_library_names_rejects(name: str) -> None:
    with pytest.raises(ScaffoldError):
        library_names(name)


def test_readme_documents_every_cli_option() -> None:
    readme = (Path(__file__).parent.parent / "README.md").read_text()
    reference = readme.split("## CLI reference", 1)[1].split("## Architecture")[
        0
    ]
    root = typer.main.get_command(app)
    missing: list[str] = []

    def walk(command: Any, trail: str) -> None:
        subcommands = getattr(command, "commands", None)
        if subcommands is not None:
            for name, sub in subcommands.items():
                walk(sub, f"{trail} {name}".strip())
            return
        if trail not in reference:
            missing.append(trail)
        for param in command.params:
            for name in (*param.opts, *param.secondary_opts):
                if (
                    name.startswith("-")
                    and name != "--help"
                    and name not in reference
                ):
                    missing.append(f"{trail} {name}")

    walk(root, "")
    assert not missing


def test_status_without_session_fails_cleanly(
    project: ProjectPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(project.root)
    result = runner.invoke(app, ["status"])
    assert result.exit_code == 1 and "no session" in result.output
    result = runner.invoke(app, ["status", "-s", "ghost"])
    assert result.exit_code == 1 and "not found" in result.output
    result = runner.invoke(app, ["status", "-s", "../x"])
    assert result.exit_code == 1 and "Invalid session id" in result.output


def test_docs_command_renders_mermaid(
    project: ProjectPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(project.root)
    result = runner.invoke(app, ["docs"])
    assert result.exit_code == 0, result.output
    assert "Diagram 1" in result.output and "flowchart LR" in result.output


def test_render_document_counts_diagrams() -> None:
    doc = "# T\n\ntext\n\n```mermaid\ngraph TD\nA-->B\n```\n\nmore\n\n```mermaid\nflowchart LR\nX-->Y\n```\n"
    assert extract_mermaid(doc) == ["graph TD\nA-->B", "flowchart LR\nX-->Y"]
    console = Console(record=True, width=80)
    assert render_document(console, doc) == 2
    assert render_document(console, doc, diagrams_only=True) == 2
    assert "A-->B" in console.export_text()


class FakeWorkshop(WorkshopClient):
    def __init__(self, project: Path, status: str | None = None) -> None:
        super().__init__(project)
        self.commands: list[tuple[str, ...]] = []
        self._status = status
        self.sandbox_home = project.parent / "sandbox-home"

    def available(self) -> bool:
        return True

    def run(
        self, *args: str, check: bool = True
    ) -> subprocess.CompletedProcess[str]:
        self.commands.append(args)
        stdout = ""
        if args[0] == "info":
            if self._status is None:
                return subprocess.CompletedProcess(args, 1, "", "not found")
            stdout = f"name: faberflow\nstatus: {self._status}\n"
        if args[0] == "exec" and "printf" in args[-1]:
            target = (
                self.sandbox_home
                / ".local/state/faberflow"
                / project_state_slug(ProjectPaths(self.project))
            )
            stdout = str(target)
        return subprocess.CompletedProcess(args, 0, stdout, "")


def test_bootstrap_launches_and_links_state(project: ProjectPaths) -> None:
    client = FakeWorkshop(project.root)
    messages: list[str] = []
    bootstrap(project, load_config(project), messages.append, client)
    verbs = [c[0] for c in client.commands]
    assert verbs == ["init", "info", "launch", "exec", "exec"]
    assert client.commands[0][:4] == (
        "init",
        "faberflow",
        "--base",
        "ubuntu@26.04",
    )
    assert "--uid" in client.commands[3] and "apt-get" in client.commands[3][-1]
    assert project.state_db.is_symlink()
    assert str(project.state_db.readlink()).startswith(str(client.sandbox_home))
    assert any("no orphaned worktrees" in m for m in messages)

    (project.root / ".workshop").mkdir(exist_ok=True)
    (project.root / ".workshop" / "faberflow.yaml").write_text(
        "name: faberflow\n"
    )
    client2 = FakeWorkshop(project.root, status="Stopped")
    bootstrap(project, load_config(project), messages.append, client2)
    assert [c[0] for c in client2.commands] == ["info", "start", "exec", "exec"]
    assert any("already linked" in m for m in messages)


def test_bootstrap_syncs_sandbox_env_for_a_library(
    project: ProjectPaths,
) -> None:
    (project.root / "pyproject.toml").write_text("[project]\n")
    client = FakeWorkshop(project.root)
    messages: list[str] = []
    bootstrap(project, load_config(project), messages.append, client)
    assert [c[0] for c in client.commands][-1] == "exec"
    sync = client.commands[-1][-1]
    assert sync.startswith("cd /project && UV_PROJECT_ENVIRONMENT=")
    assert "uv sync --no-install-project --group dev" in sync
    assert str(client.sandbox_home) in sync
    assert any("synced project environment" in m for m in messages)


def test_activate_sandbox_venv_prepends_path(
    project: ProjectPaths, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("PATH", "/usr/bin")
    monkeypatch.delenv("VIRTUAL_ENV", raising=False)
    assert activate_sandbox_venv(project) is None

    state = tmp_path / "sandbox" / "state"
    (state / "venv" / "bin").mkdir(parents=True)
    project.state_db.symlink_to(state / "state.db")
    assert activate_sandbox_venv(project) is None

    (state / "venv" / "bin" / "python").write_text("")
    assert activate_sandbox_venv(project) == state / "venv"
    assert activate_sandbox_venv(project) == state / "venv"
    assert os.environ["PATH"] == f"{state / 'venv' / 'bin'}:/usr/bin"
    assert os.environ["VIRTUAL_ENV"] == str(state / "venv")


def test_bootstrap_requires_workshop(project: ProjectPaths) -> None:
    class Missing(FakeWorkshop):
        def available(self) -> bool:
            return False

    with pytest.raises(WorkshopError, match="not installed"):
        bootstrap(project, load_config(project), print, Missing(project.root))


def test_state_slug_separates_same_named_projects(tmp_path: Path) -> None:
    a = ProjectPaths(tmp_path / "one" / "app")
    b = ProjectPaths(tmp_path / "two" / "app")
    assert project_state_slug(a).startswith("app-")
    assert project_state_slug(a) != project_state_slug(b)


def test_preflight_orphan_check_is_read_only(project: ProjectPaths) -> None:
    stray = project.worktrees_dir / "s1" / "t1"
    stray.mkdir(parents=True)
    git(
        project.root,
        "worktree",
        "add",
        "-q",
        "-b",
        "ff/x",
        str(project.worktrees_dir / "s1" / "t2"),
    )
    meta = project.root / ".git" / "worktrees" / "ghost"
    meta.mkdir()
    (meta / "gitdir").write_text("/project/.faberflow/worktrees/s9/gone/.git\n")
    report = preflight_orphan_check(project)
    assert report.stray_directories == [stray]
    assert report.dangling_metadata == ["ghost"]
    assert meta.exists()


def test_worktree_ensure_never_deletes_unknown_dirs(
    project: ProjectPaths,
) -> None:
    manager = WorktreeManager(project)
    path = project.task_worktree("s1", "t1")
    path.mkdir(parents=True)
    (path / "precious.txt").write_text("keep")
    with pytest.raises(WorktreeSafetyError, match="not a registered"):
        manager.ensure(path, "ff/s1/tasks/t1", "HEAD")
    assert (path / "precious.txt").read_text() == "keep"

    other = project.task_worktree("s1", "t2")
    manager.ensure(other, "ff/s1/tasks/t2", "HEAD")
    assert not manager.is_dirty(other)
    with pytest.raises(WorktreeSafetyError, match="expected"):
        manager.ensure(other, "ff/s1/tasks/elsewhere", "HEAD")
    (other / "new.txt").write_text("x")
    assert manager.is_dirty(other)


def test_status_gc_and_reset_commands(
    project: ProjectPaths, fake_suite, monkeypatch: pytest.MonkeyPatch
) -> None:
    from faberflow.graph import Runtime, build_graphs
    from faberflow.persistence import open_checkpointer
    from faberflow.session import (
        apply_gate_decision,
        continue_master,
        start_master,
    )
    from faberflow.state import HumanDecision

    fake_suite.green_failures["t-mul"] = 10
    config = load_config(project)
    config.limits.max_green_retries = 1
    with open_checkpointer(project.state_db) as saver:
        graphs = build_graphs(Runtime(project, config, fake_suite), saver)
        start_master(graphs, "cli-s", "objective")
        apply_gate_decision(
            graphs, "cli-s", "task_approval", HumanDecision(action="approve")
        )
        continue_master(graphs, "cli-s")
    project.write_current_session("cli-s")
    monkeypatch.chdir(project.root)

    result = runner.invoke(app, ["status"])
    assert result.exit_code == 0, result.output
    assert (
        "gate_blocked_tasks" in result.output
        and "blocked" in result.output
        and "completed" in result.output
    )

    result = runner.invoke(app, ["gc", "--yes"])
    assert result.exit_code == 0, result.output
    # The session is still paused, so even finished task worktrees are owned.
    assert "No orphaned worktrees" in result.output
    assert project.task_worktree("cli-s", "t-add").exists()
    assert project.task_worktree("cli-s", "t-mul").exists()

    stray = project.worktrees_dir / "old-s" / "t-x"
    stray.mkdir(parents=True)
    (stray / "notes.txt").write_text("unsaved")
    result = runner.invoke(app, ["gc", "--yes"])
    assert result.exit_code == 0, result.output
    assert "not registered" in result.output and stray.exists()
    result = runner.invoke(app, ["gc", "--yes", "--discard-dirty"])
    assert result.exit_code == 0, result.output
    assert not stray.exists()

    result = runner.invoke(app, ["reset-worktree", "t-mul", "--yes"])
    assert result.exit_code == 0, result.output
    assert not project.task_worktree("cli-s", "t-mul").exists()


class _Answer:
    def __init__(self, value: object) -> None:
        self.value = value

    def ask(self) -> object:
        return self.value


def _scripted_questionary(
    monkeypatch: pytest.MonkeyPatch, picks: dict[str, object]
) -> list[str]:
    asked: list[str] = []

    def select(message: str, choices: list, **_: object) -> _Answer:
        asked.append(message)
        for prefix, value in picks.items():
            if message.startswith(prefix):
                return _Answer(value(choices) if callable(value) else value)
        raise AssertionError(f"unexpected prompt {message!r}")

    monkeypatch.setattr("faberflow.cli.questionary.select", select)
    monkeypatch.setattr(
        "faberflow.cli.questionary.text",
        lambda message, **_: _Answer("be precise"),
    )
    return asked


class _NoEngines:
    """Stands in for EngineRegistry: no credentials, no providers."""

    def __init__(self, _llm: object) -> None:
        pass

    def __enter__(self) -> _NoEngines:
        return self

    def __exit__(self, *_exc: object) -> None:
        return None

    def preflight(self) -> None:
        return None


def test_run_command_end_to_end(
    project: ProjectPaths, fake_suite, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(project.root)
    monkeypatch.setattr("faberflow.cli.EngineRegistry", _NoEngines)
    monkeypatch.setattr(
        "faberflow.cli.LLMAgentSuite", lambda *a, **k: fake_suite
    )
    fake_suite.green_failures["t-mul"] = 10
    asked = _scripted_questionary(
        monkeypatch,
        {
            "Approve the task plan?": "approve",
            "Select a blocked task:": lambda choices: choices[0].value,
            "Action for t-mul": "retry",
            "Approve integration?": "approve",
        },
    )

    result = runner.invoke(
        app, ["run", "-s", "cli-run", "-o", "Add operations"]
    )
    assert result.exit_code == 0, result.output
    assert "faberflow run --resume" in result.output
    assert project.read_current_session() == "cli-run"

    fake_suite.green_failures["t-mul"] = 0
    result = runner.invoke(app, ["run", "--resume"])
    assert result.exit_code == 0, result.output
    assert "Session cli-run finished" in result.output
    assert asked == [
        "Approve the task plan?",
        "Select a blocked task:",
        "Action for t-mul (red=0 green=5 syntax=0):",
        "Approve integration?",
    ]

    result = runner.invoke(app, ["run", "--resume"])
    assert "No blocked tasks." in result.output
    result = runner.invoke(app, ["run", "--resume", "-s", "never-started"])
    assert result.exit_code == 1 and "does not exist" in result.output


def _cli_suite(monkeypatch: pytest.MonkeyPatch, project, fake_suite) -> None:
    monkeypatch.chdir(project.root)
    monkeypatch.setattr("faberflow.cli.EngineRegistry", _NoEngines)
    monkeypatch.setattr(
        "faberflow.cli.LLMAgentSuite", lambda *a, **k: fake_suite
    )
    fake_suite.ops = ("add",)


def test_task_infra_pause_offers_only_reverification(
    project: ProjectPaths,
    fake_suite,
    runner_faults,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _cli_suite(monkeypatch, project, fake_suite)
    runner_faults.infra_on = {2}
    offered: list[str] = []
    asked = _scripted_questionary(
        monkeypatch,
        {
            "Approve the task plan?": "approve",
            "Select a blocked task:": lambda choices: choices[0].value,
            "Action for t-add": lambda choices: (
                offered.extend(choices),
                "resume",
            )[1],
            "Approve integration?": "approve",
        },
    )
    result = runner.invoke(app, ["run", "-s", "cli-infra", "-o", "Add"])
    assert result.exit_code == 0, result.output
    result = runner.invoke(app, ["run", "--resume"])
    assert result.exit_code == 0, result.output
    assert "Session cli-infra finished" in result.output
    assert offered == ["resume", "abort"]
    assert asked[2] == "Action for t-add (red=0 green=0 syntax=0):"


def test_integration_infra_pause_is_presented_as_verification(
    project: ProjectPaths,
    fake_suite,
    runner_faults,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _cli_suite(monkeypatch, project, fake_suite)
    runner_faults.only_in = project.integration_worktree("cli-int")
    runner_faults.infra_on = {1}
    _scripted_questionary(
        monkeypatch,
        {
            "Approve the task plan?": "approve",
            "Action:": "resume",
            "Approve integration?": "approve",
        },
    )
    result = runner.invoke(app, ["run", "-s", "cli-int", "-o", "Add"])
    assert result.exit_code == 0, result.output
    assert "Verification paused" in result.output
    assert "could not start" in result.output
    assert "merge the task branch" not in result.output
    assert "Session cli-int finished" in result.output


def test_planning_failure_gate_offers_retry(
    project: ProjectPaths, fake_suite, monkeypatch: pytest.MonkeyPatch
) -> None:
    _cli_suite(monkeypatch, project, fake_suite)
    script_architect(fake_suite, ["schema"] * 3)
    offered: list[str] = []
    asked = _scripted_questionary(
        monkeypatch,
        {
            "Retry planning?": lambda choices: (
                offered.extend(choices),
                "retry",
            )[1],
            "Approve the task plan?": "approve",
            "Approve integration?": "approve",
        },
    )
    result = runner.invoke(app, ["run", "-s", "cli-plan", "-o", "Add"])
    assert result.exit_code == 0, result.output
    assert "Planning failed" in result.output
    assert "Session cli-plan finished" in result.output
    assert offered == ["retry", "abort"]
    assert asked[:2] == ["Retry planning?", "Approve the task plan?"]


@pytest.mark.parametrize(
    ("interrupt", "recovery", "actions"),
    [
        (False, None, ["retry", "abort"]),
        (True, None, ["resume", "retry", "abort"]),
        (True, RecoveryKind.INFRA, ["resume", "abort"]),
        (True, RecoveryKind.TEST_MUTATION, ["resume", "retry", "abort"]),
        (True, RecoveryKind.UNCERTAIN_OPERATION, ["retry", "abort"]),
    ],
)
def test_blocked_task_actions(
    interrupt: bool, recovery: RecoveryKind | None, actions: list[str]
) -> None:
    blocked = BlockedTask("t", "s:task:t", "n", interrupt, "", "", "", recovery)
    assert blocked.actions == actions
