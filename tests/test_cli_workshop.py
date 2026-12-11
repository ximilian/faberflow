from __future__ import annotations

import io
import subprocess
import threading
from pathlib import Path
from typing import Any

import pytest
import typer.main
from rich.console import Console
from typer.testing import CliRunner

from faberflow import (
    COMMIT_METADATA_FILE,
    __version__,
    _base_version,
    _resolve_version,
    cli,
    format_version,
)
from faberflow.cli import app
from faberflow.config import load_config
from faberflow.docs import extract_mermaid, render_document
from faberflow.git import describe_revision
from faberflow.graph.runtime import HaltRegistry
from faberflow.helptopics import OVERVIEW, TOPICS, topic_text
from faberflow.paths import ProjectPaths
from faberflow.prompts import PROMPT_NAMES
from faberflow.session import BlockedTask
from faberflow.state import (
    ArchitecturePlan,
    MasterState,
    ModuleContract,
    RecoveryKind,
    SymbolStub,
    TaskRecord,
    TaskStatus,
)
from faberflow.workshop import (
    WorkshopClient,
    WorkshopError,
    _stamp_wheel_commit,
    bootstrap,
    build_wheel,
    find_source_checkout,
    install_into_sandbox,
    open_shell,
    preflight_orphan_check,
    project_state_slug,
    sandbox_uri,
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
    assert {p.stem for p in paths.prompts_dir.glob("*.md")} == set(PROMPT_NAMES)
    gitignore = (git_repo / ".gitignore").read_text()
    assert (
        ".faberflow/state.db*" in gitignore
        and ".faberflow/worktrees/" in gitignore
    )
    assert ".venv/" in gitignore
    assert config.language.test_command.startswith("uv run python -m pytest")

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


def test_init_creates_no_project_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    assert runner.invoke(app, ["init"]).exit_code == 0
    assert {p.name for p in tmp_path.iterdir()} == {
        ".faberflow",
        ".gitignore",
        "README.md",
        "docs",
    }
    assert ".faberflow/vendor/" in (tmp_path / ".gitignore").read_text()


def test_help_commands_topic_documents_every_cli_option() -> None:
    reference = topic_text("commands")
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


def test_help_topics_match_packaged_files() -> None:
    folder = Path(__file__).parent.parent / "src/faberflow/templates/help"
    assert {p.stem for p in folder.glob("*.md")} == {OVERVIEW, *TOPICS}
    overview = topic_text(OVERVIEW)
    assert all(f"`{name}`" in overview for name in TOPICS)
    with pytest.raises(KeyError):
        topic_text("nope")


def test_readme_points_to_help() -> None:
    readme = (Path(__file__).parent.parent / "README.md").read_text()
    assert "faberflow help" in readme


def test_help_without_arguments_shows_overview_and_topics() -> None:
    result = runner.invoke(app, ["help"])
    assert result.exit_code == 0, result.output
    assert "Typical session" in result.output
    for name in TOPICS:
        assert name in result.output


@pytest.mark.parametrize("name", sorted(TOPICS))
def test_help_renders_every_topic(name: str) -> None:
    result = runner.invoke(app, ["help", name])
    assert result.exit_code == 0, result.output
    assert result.output.strip()


@pytest.mark.parametrize(
    "words", [["run"], ["reset-worktree"], ["roadmap", "run"], ["help"]]
)
def test_help_command_matches_command_help(words: list[str]) -> None:
    via_help = runner.invoke(app, ["help", *words])
    direct = runner.invoke(app, [*words, "--help"])
    assert via_help.exit_code == 0, via_help.output
    assert via_help.output == direct.output


def test_help_unknown_name_lists_topics_and_exits_2() -> None:
    result = runner.invoke(app, ["help", "nope"])
    assert result.exit_code == 2
    assert "workflow" in result.output
    assert runner.invoke(app, ["help", "roadmap", "nope"]).exit_code == 2


def test_help_topic_takes_precedence_over_command_group() -> None:
    result = runner.invoke(app, ["help", "roadmap"])
    assert result.exit_code == 0, result.output
    assert "Roadmaps: a milestone of features" in result.output


def test_command_help_shows_audience_tags() -> None:
    result = runner.invoke(app, ["--help"])
    assert "[host]" in result.output
    assert "[sandbox]" in result.output


def test_every_command_has_an_audience_tag() -> None:
    tags = ("\\[host]", "\\[sandbox]", "\\[any]")
    untagged: list[str] = []

    def walk(command: Any, trail: str) -> None:
        subcommands = getattr(command, "commands", None)
        if subcommands is not None:
            for name, sub in subcommands.items():
                walk(sub, f"{trail} {name}".strip())
            return
        if not (command.help or "").startswith(tags):
            untagged.append(trail)

    walk(typer.main.get_command(app), "")
    assert not untagged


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
    def __init__(
        self,
        project: Path,
        status: str | None = None,
        hostname: str | None = "faberflow.demo.wp",
    ) -> None:
        super().__init__(project)
        self.commands: list[tuple[str, ...]] = []
        self._status = status
        self._hostname = hostname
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
            if self._hostname is not None:
                stdout += f"hostname: {self._hostname}\n"
        if args[0] == "exec" and "printf" in args[-1]:
            target = (
                self.sandbox_home
                / ".local/state/faberflow"
                / project_state_slug(ProjectPaths(self.project))
            )
            stdout = str(target)
        if args[0] == "exec" and "faberflow version" in args[-1]:
            stdout = f"{__version__}\n"
        return subprocess.CompletedProcess(args, 0, stdout, "")

    def sandbox_commands(self, needle: str) -> list[str]:
        return [
            c[-1] for c in self.commands if c[0] == "exec" and needle in c[-1]
        ]


def fake_builder(source: Path, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    wheel = out_dir / "faberflow-0.1.0-py3-none-any.whl"
    wheel.write_bytes(b"wheel")
    return wheel


def test_bootstrap_launches_and_links_state(project: ProjectPaths) -> None:
    client = FakeWorkshop(project.root)
    messages: list[str] = []
    bootstrap(
        project, load_config(project), messages.append, client, fake_builder
    )
    verbs = [c[0] for c in client.commands]
    assert verbs == ["init", "info", "launch", "exec", "exec", "exec", "exec"]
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
    bootstrap(
        project, load_config(project), messages.append, client2, fake_builder
    )
    assert [c[0] for c in client2.commands] == [
        "info",
        "start",
        "exec",
        "exec",
        "exec",
        "exec",
    ]
    assert any("already linked" in m for m in messages)


def test_bootstrap_installs_a_source_checkout_as_a_wheel(
    project: ProjectPaths, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    source = tmp_path / "faberflow-src"
    monkeypatch.setattr(
        "faberflow.workshop.find_source_checkout", lambda: source
    )
    built: list[tuple[Path, Path]] = []

    def builder(src: Path, out: Path) -> Path:
        built.append((src, out))
        return fake_builder(src, out)

    client = FakeWorkshop(project.root)
    messages: list[str] = []
    bootstrap(project, load_config(project), messages.append, client, builder)
    assert built == [(source, project.vendor_dir)]
    (install,) = client.sandbox_commands("uv tool install")
    assert install == (
        "uv tool install --force --reinstall "
        "'faberflow @ file:///project/.faberflow/vendor/"
        "faberflow-0.1.0-py3-none-any.whl'"
    )
    assert client.sandbox_commands("faberflow version") == [
        "bash -lc 'faberflow version'"
    ]
    assert any(
        f"faberflow {format_version()} is available in the sandbox" in m
        for m in messages
    )


def test_bootstrap_installs_a_release_when_not_a_checkout(
    project: ProjectPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("faberflow.workshop.find_source_checkout", lambda: None)
    config = load_config(project)
    config.llm.default = config.llm.default.model_copy(
        update={"provider": "copilot", "temperature": None, "seed": None}
    )
    client = FakeWorkshop(project.root)

    def never(src: Path, out: Path) -> Path:
        raise AssertionError("no wheel is built for a release install")

    bootstrap(project, config, lambda _m: None, client, never)
    (install,) = client.sandbox_commands("uv tool install")
    assert install == (
        f"uv tool install --force --reinstall 'faberflow[copilot]=={__version__}'"
    )


def test_find_source_checkout_is_this_repository() -> None:
    assert find_source_checkout() == Path(__file__).resolve().parent.parent


def test_version_command_includes_commit_hash(
    git_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    head = git(git_repo, "rev-parse", "--short", "HEAD").strip()
    commit = describe_revision(Path(__file__).resolve().parent.parent)
    assert commit
    assert __version__ == f"{_base_version}.{commit}"
    sink = io.StringIO()
    monkeypatch.setattr(
        cli,
        "console",
        Console(
            file=sink,
            force_terminal=True,
            color_system="standard",
            highlight=False,
        ),
    )
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0, result.output
    assert sink.getvalue() == f"\x1b[1;32m{__version__}\x1b[0m\n"

    assert describe_revision(git_repo) == head
    (git_repo / "calc" / "registry.py").write_text(" dirty\n")
    assert describe_revision(git_repo) == f"{head}-dirty"
    assert describe_revision(git_repo.parent) == ""

    class _Dist:
        def __init__(self, text: str | None) -> None:
            self._text = text

        def read_text(self, name: str) -> str | None:
            assert name == COMMIT_METADATA_FILE
            return self._text

    monkeypatch.setattr(
        "faberflow.distribution", lambda _name: _Dist("abc1234\n")
    )
    assert _resolve_version() == f"{_base_version}.abc1234"

    monkeypatch.setattr("faberflow.distribution", lambda _name: _Dist(None))
    monkeypatch.setattr("faberflow.describe_revision", lambda _repo: "")
    assert _resolve_version() == _base_version


def test_stamp_wheel_commit_writes_dist_info_and_record(tmp_path: Path) -> None:
    import zipfile

    wheel = tmp_path / "faberflow-0.1.0-py3-none-any.whl"
    dist_info = "faberflow-0.1.0.dist-info"
    with zipfile.ZipFile(wheel, "w") as zf:
        zf.writestr("faberflow/__init__.py", b"")
        zf.writestr(f"{dist_info}/RECORD", b"faberflow/__init__.py,sha256=,0\n")
    _stamp_wheel_commit(wheel, "deadbeef")
    with zipfile.ZipFile(wheel, "r") as zf:
        assert (
            zf.read(f"{dist_info}/{COMMIT_METADATA_FILE}").decode()
            == "deadbeef\n"
        )
        record = zf.read(f"{dist_info}/RECORD").decode()
    assert f"{dist_info}/{COMMIT_METADATA_FILE},sha256=" in record


def test_build_wheel_reports_failures(tmp_path: Path) -> None:
    with pytest.raises(WorkshopError, match="uv build failed"):
        build_wheel(tmp_path / "not-a-project", tmp_path / "out")


def test_bootstrap_requires_workshop(project: ProjectPaths) -> None:
    class Missing(FakeWorkshop):
        def available(self) -> bool:
            return False

    with pytest.raises(WorkshopError, match="not installed"):
        bootstrap(project, load_config(project), print, Missing(project.root))


def test_install_requires_a_running_sandbox(project: ProjectPaths) -> None:
    client = FakeWorkshop(project.root)
    with pytest.raises(WorkshopError, match=r"not running.*bootstrap"):
        install_into_sandbox(
            project, load_config(project), print, client, fake_builder
        )
    assert [c[0] for c in client.commands] == ["info"]


def test_install_only_touches_the_installed_faberflow(
    project: ProjectPaths, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        "faberflow.workshop.find_source_checkout",
        lambda: tmp_path / "faberflow-src",
    )
    stale_prompt = project.prompts_dir / "builder.md"
    stale_prompt.parent.mkdir(parents=True, exist_ok=True)
    stale_prompt.write_text("stale prompt\n")
    client = FakeWorkshop(project.root, status="Ready")
    messages: list[str] = []
    install_into_sandbox(
        project, load_config(project), messages.append, client, fake_builder
    )
    verbs = {c[0] for c in client.commands}
    assert verbs <= {"info", "exec"}
    assert not client.sandbox_commands("apt-get")
    assert client.sandbox_commands("uv tool install")
    assert any(
        f"faberflow {format_version()} is available in the sandbox" in m
        for m in messages
    )
    assert any("refreshed prompt templates: builder.md" in m for m in messages)
    assert "write_whole_file" in stale_prompt.read_text()
    assert (project.prompts_dir / "task_review.md").is_file()


def test_open_shell_and_cli_command(
    project: ProjectPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = load_config(project)
    opened: list[str] = []

    class Shell(FakeWorkshop):
        def shell(self, name: str) -> int:
            opened.append(name)
            return 3

    assert open_shell(project, config, Shell(project.root, "Ready")) == 3
    assert opened == ["faberflow"]

    class Missing(Shell):
        def available(self) -> bool:
            return False

    with pytest.raises(WorkshopError, match="not installed"):
        open_shell(project, config, Missing(project.root, "Ready"))
    with pytest.raises(WorkshopError, match=r"not running.*bootstrap"):
        open_shell(project, config, Shell(project.root, "Stopped"))
    with pytest.raises(WorkshopError, match=r"missing.*bootstrap"):
        open_shell(project, config, Shell(project.root))
    assert opened == ["faberflow"]

    nested = project.root / "src" / "pkg"
    nested.mkdir(parents=True)
    monkeypatch.chdir(nested)
    monkeypatch.setattr(
        "faberflow.workshop.WorkshopClient",
        lambda root: Shell(root, "Ready"),
    )
    res = runner.invoke(app, ["shell"])
    assert res.exit_code == 3, res.output
    assert opened == ["faberflow", "faberflow"]

    monkeypatch.setattr(
        "faberflow.workshop.WorkshopClient",
        lambda root: Shell(root, "Stopped"),
    )
    res = runner.invoke(app, ["shell"])
    assert res.exit_code == 1
    assert "not running" in res.output


def test_workshop_client_shell_argv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[list[str], dict[str, object]]] = []

    def fake_run(
        argv: list[str], **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        calls.append((argv, kwargs))
        return subprocess.CompletedProcess(argv, 7)

    monkeypatch.setattr("faberflow.workshop.subprocess.run", fake_run)
    assert WorkshopClient(tmp_path).shell("dev") == 7
    assert calls == [
        (
            ["workshop", "--project", str(tmp_path), "shell", "dev"],
            {"check": False},
        )
    ]


def test_sandbox_uri_and_cli_command(
    project: ProjectPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = load_config(project)
    ready = FakeWorkshop(project.root, status="Ready")
    assert ready.hostname("faberflow") == "faberflow.demo.wp"
    assert (
        sandbox_uri(project, config, client=ready)
        == "vscode-remote://ssh-remote+faberflow.demo.wp/project"
    )
    assert (
        sandbox_uri(project, config, ssh=True, client=ready)
        == "faberflow.demo.wp"
    )

    class Missing(FakeWorkshop):
        def available(self) -> bool:
            return False

    with pytest.raises(WorkshopError, match="not installed"):
        sandbox_uri(project, config, client=Missing(project.root))

    stopped = FakeWorkshop(project.root, status="Stopped")
    with pytest.raises(WorkshopError, match=r"not running.*bootstrap"):
        sandbox_uri(project, config, client=stopped)

    no_host = FakeWorkshop(project.root, status="Ready", hostname="")
    assert no_host.hostname("faberflow") is None
    with pytest.raises(WorkshopError, match="did not report a hostname"):
        sandbox_uri(project, config, client=no_host)

    monkeypatch.chdir(project.root)
    monkeypatch.setattr(
        "faberflow.workshop.WorkshopClient",
        lambda root: FakeWorkshop(root, status="Ready"),
    )
    res = runner.invoke(app, ["uri"])
    assert res.exit_code == 0, res.output
    assert (
        res.output.strip()
        == "vscode-remote://ssh-remote+faberflow.demo.wp/project"
    )
    for flag in ("--ssh", "--host", "-H"):
        res_ssh = runner.invoke(app, ["uri", flag])
        assert res_ssh.exit_code == 0, res_ssh.output
        assert res_ssh.output.strip() == "faberflow.demo.wp"

    monkeypatch.setattr(
        "faberflow.workshop.WorkshopClient",
        lambda root: FakeWorkshop(root, status=None),
    )
    failed = runner.invoke(app, ["uri"])
    assert failed.exit_code == 1
    assert "not running" in failed.output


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

    fake_suite.build_failures["t-mul"] = 10
    config = load_config(project)
    config.limits.max_build_retries = 1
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
        and "Usage" in result.output
    )

    from faberflow.audit import AuditLog
    from faberflow.config import dump_config

    log = AuditLog(project.session_logs("cli-s"))
    log.master(
        "llm_turn",
        usage={"input_tokens": 1200, "output_tokens": 200, "cost": 0.005},
    )
    log.task(
        "t-add",
        "llm_turn",
        usage={"input_tokens": 2400, "output_tokens": 300, "cost": 0.01},
    )
    result = runner.invoke(app, ["status"])
    assert result.exit_code == 0, result.output
    assert "$0.0150" in result.output and "$0.0100" in result.output
    assert "planning/docs" in result.output

    config.llm.show_usage = False
    project.config_file.write_text(dump_config(config), encoding="utf-8")
    result = runner.invoke(app, ["status"])
    assert result.exit_code == 0, result.output
    assert "Usage" not in result.output and "$0.0150" not in result.output
    config.llm.show_usage = True
    project.config_file.write_text(dump_config(config), encoding="utf-8")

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
    assert "Run faberflow run to re-dispatch it." in result.output
    assert not project.task_worktree("cli-s", "t-mul").exists()

    (project.session_logs("cli-s") / "master.jsonl").write_text(
        '{"event": "roadmap_feature_start"}\n'
    )
    roadmap_reset = runner.invoke(app, ["reset-worktree", "t-mul", "--yes"])
    assert roadmap_reset.exit_code == 0, roadmap_reset.output
    assert (
        "Run faberflow roadmap run to re-dispatch it." in roadmap_reset.output
    )


class _Answer:
    def __init__(self, value: object) -> None:
        self.value = value

    def ask(self) -> object:
        return self.value


def _scripted_questionary(
    monkeypatch: pytest.MonkeyPatch,
    picks: dict[str, object],
    text: object = "be precise",
) -> list[str]:
    asked: list[str] = []

    def select(message: str, choices: list, **_: object) -> _Answer:
        asked.append(message)
        for prefix, value in picks.items():
            if message.startswith(prefix):
                return _Answer(value(choices) if callable(value) else value)
        raise AssertionError(f"unexpected prompt {message!r}")

    monkeypatch.setattr("questionary.select", select)
    monkeypatch.setattr(
        "questionary.text",
        lambda message, **_: _Answer(text),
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
    monkeypatch.setattr("faberflow.providers.EngineRegistry", _NoEngines)
    monkeypatch.setattr(
        "faberflow.agents.LLMAgentSuite", lambda *a, **k: fake_suite
    )
    fake_suite.build_failures["t-mul"] = 10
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
    assert "faberflow doctor -s cli-run" in result.output
    assert project.read_current_session() == "cli-run"

    fake_suite.build_failures["t-mul"] = 0
    result = runner.invoke(app, ["run", "--resume"])
    assert result.exit_code == 0, result.output
    assert "Session cli-run finished" in result.output
    assert (
        "Next: git merge --no-ff faberflow/cli-run/integration"
        " && faberflow gc -y" in result.output
    )
    assert asked == [
        "Approve the task plan?",
        "Select a blocked task:",
        # The build retry ceiling blocks the task.
        "Action for t-mul (build=3 review=0):",
        "Approve integration?",
    ]

    result = runner.invoke(app, ["run", "--resume"])
    assert "No blocked tasks." in result.output
    result = runner.invoke(app, ["run", "--resume", "-s", "never-started"])
    assert result.exit_code == 1 and "does not exist" in result.output


def test_run_resume_replan_revises_the_plan_and_keeps_finished_work(
    project: ProjectPaths, fake_suite, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(project.root)
    monkeypatch.setattr("faberflow.providers.EngineRegistry", _NoEngines)
    monkeypatch.setattr(
        "faberflow.agents.LLMAgentSuite", lambda *a, **k: fake_suite
    )
    fake_suite.roadblocks["t-mul"] = ("plan", "the port hides a state")
    asked = _scripted_questionary(
        monkeypatch,
        {
            "Approve the task plan?": "approve",
            "Select a blocked task:": lambda choices: choices[0].value,
            "Action for t-mul": "replan",
            "Approve integration?": "approve",
        },
        text="expose the state",
    )
    result = runner.invoke(app, ["run", "-s", "cli-replan", "-o", "Add"])
    assert result.exit_code == 0, result.output

    result = runner.invoke(app, ["run", "--resume"])
    assert result.exit_code == 0, result.output
    assert "Revising the plan from t-mul" in result.output
    # The revised plan is approved again before anything is rebuilt.
    assert asked == [
        "Approve the task plan?",
        "Select a blocked task:",
        "Action for t-mul (build=0 review=0):",
        "Approve the task plan?",
        "Approve integration?",
    ]
    assert "Re-plan" in result.output and "keep (replay" in result.output
    assert "Session cli-replan finished" in result.output
    architect = [f for c, f in fake_suite.calls if c == "software_architect"]
    assert "expose the state" in architect[-1]


def test_sync_base_command_syncs_blocked_tasks(
    project: ProjectPaths, fake_suite, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(project.root)
    monkeypatch.setattr("faberflow.providers.EngineRegistry", _NoEngines)
    monkeypatch.setattr(
        "faberflow.agents.LLMAgentSuite", lambda *a, **k: fake_suite
    )
    fake_suite.roadblocks["t-mul"] = ("environment", "needs calc/helper.py")
    _scripted_questionary(monkeypatch, {"Approve the task plan?": "approve"})
    result = runner.invoke(app, ["run", "-s", "cli-sync", "-o", "Add"])
    assert result.exit_code == 1 and "Tests cannot run" in result.output
    (project.root / "calc/helper.py").write_text("HELP = 1\n")
    git(project.root, "add", "calc/helper.py")
    git(project.root, "commit", "-q", "-m", "fix: helper")

    result = runner.invoke(app, ["sync-base", "t-mul"])
    assert result.exit_code == 0, result.output
    assert "t-mul: synced" in result.output
    worktree = project.task_worktree("cli-sync", "t-mul")
    assert (worktree / "calc/helper.py").is_file()

    result = runner.invoke(app, ["sync-base"])
    assert result.exit_code == 0, result.output
    assert "t-mul: current" in result.output
    result = runner.invoke(app, ["sync-base", "t-add"])
    assert result.exit_code == 1
    assert "not paused at the blocker gate: t-add" in result.output


def test_run_resume_syncs_from_the_task_prompt_then_resumes(
    project: ProjectPaths, fake_suite, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(project.root)
    monkeypatch.setattr("faberflow.providers.EngineRegistry", _NoEngines)
    monkeypatch.setattr(
        "faberflow.agents.LLMAgentSuite", lambda *a, **k: fake_suite
    )
    fake_suite.roadblocks["t-mul"] = ("environment", "needs calc/helper.py")
    _scripted_questionary(monkeypatch, {"Approve the task plan?": "approve"})
    runner.invoke(app, ["run", "-s", "cli-sync-one", "-o", "Add"])
    (project.root / "calc/helper.py").write_text("HELP = 1\n")
    git(project.root, "add", "calc/helper.py")
    git(project.root, "commit", "-q", "-m", "fix: helper")

    answers = iter(["sync-base", "resume"])
    asked = _scripted_questionary(
        monkeypatch,
        {
            "Select a blocked task:": lambda choices: choices[0].value,
            "Action for t-mul": lambda _choices: next(answers),
            "Approve integration?": "approve",
        },
    )
    result = runner.invoke(app, ["run", "--resume"])
    assert "t-mul: synced" in result.output
    # The prompt comes back after the sync, so the task can be resumed.
    assert [a.startswith("Action for t-mul") for a in asked].count(True) == 2
    worktree = project.task_worktree("cli-sync-one", "t-mul")
    assert (worktree / "calc/helper.py").is_file()


def test_cancelling_retry_guidance_does_not_resume_task(
    project: ProjectPaths, fake_suite, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(project.root)
    monkeypatch.setattr("faberflow.providers.EngineRegistry", _NoEngines)
    monkeypatch.setattr(
        "faberflow.agents.LLMAgentSuite", lambda *a, **k: fake_suite
    )
    fake_suite.build_failures["t-mul"] = 10
    _scripted_questionary(monkeypatch, {"Approve the task plan?": "approve"})
    result = runner.invoke(
        app, ["run", "-s", "cli-cancel", "-o", "Add operations"]
    )
    assert result.exit_code == 0, result.output
    assert "faberflow run --resume" in result.output

    resumed: list[object] = []
    monkeypatch.setattr(
        "faberflow.session.resume_task", lambda *a: resumed.append(a)
    )
    asked = _scripted_questionary(
        monkeypatch,
        {
            "Select a blocked task:": lambda choices: choices[0].value,
            "Action for t-mul": "retry",
        },
        text=None,
    )
    result = runner.invoke(app, ["run", "--resume"])
    assert result.exit_code == 0, result.output
    assert asked[-1].startswith("Action for t-mul")
    assert resumed == []


def test_suspending_a_blocked_task_keeps_it_resumable(
    project: ProjectPaths, fake_suite, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(project.root)
    monkeypatch.setattr("faberflow.providers.EngineRegistry", _NoEngines)
    monkeypatch.setattr(
        "faberflow.agents.LLMAgentSuite", lambda *a, **k: fake_suite
    )
    fake_suite.build_failures["t-mul"] = 10
    _scripted_questionary(monkeypatch, {"Approve the task plan?": "approve"})
    result = runner.invoke(
        app, ["run", "-s", "cli-suspend", "-o", "Add operations"]
    )
    assert result.exit_code == 0, result.output

    resumed: list[object] = []
    monkeypatch.setattr(
        "faberflow.session.resume_task", lambda *a: resumed.append(a)
    )
    offered: list[str] = []
    _scripted_questionary(
        monkeypatch,
        {
            "Select a blocked task:": lambda choices: choices[0].value,
            "Action for t-mul": lambda choices: (
                offered.extend(choices),
                "suspend",
            )[1],
        },
    )
    result = runner.invoke(app, ["run", "--resume"])
    assert result.exit_code == 0, result.output
    assert offered[-1] == "suspend"
    assert "abort" in offered
    assert "Suspended t-mul" in result.output
    assert resumed == []

    asked = _scripted_questionary(
        monkeypatch,
        {
            "Select a blocked task:": lambda choices: choices[0].value,
            "Action for t-mul": "suspend",
        },
    )
    result = runner.invoke(app, ["run", "--resume"])
    assert result.exit_code == 0, result.output
    assert asked[-1].startswith("Action for t-mul")


def test_suspend_is_a_menu_entry_not_a_gate_action() -> None:
    from faberflow.cli import _SUSPEND, _gate_actions
    from faberflow.graph import GATE_INTEGRATION, GATE_VERIFICATION

    state = MasterState(session_id="s", objective="o")
    for gate in (GATE_INTEGRATION, GATE_VERIFICATION):
        assert _SUSPEND not in _gate_actions(gate, state)


def test_suspending_at_a_gate_decides_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from faberflow.cli import _ask_integration

    state = MasterState(session_id="s", objective="o")
    picked: list[list[str]] = []
    _scripted_questionary(
        monkeypatch,
        {
            "Approve integration?": lambda choices: (
                picked.append(list(choices)),
                "suspend",
            )[1]
        },
    )
    assert _ask_integration(state) is None
    assert picked == [["approve", "abort", "suspend"]]


def _cli_suite(monkeypatch: pytest.MonkeyPatch, project, fake_suite) -> None:
    monkeypatch.chdir(project.root)
    monkeypatch.setattr("faberflow.providers.EngineRegistry", _NoEngines)
    monkeypatch.setattr(
        "faberflow.agents.LLMAgentSuite", lambda *a, **k: fake_suite
    )
    fake_suite.ops = ("add",)


def test_task_infra_pause_offers_only_reverification(
    project: ProjectPaths,
    fake_suite,
    runner_faults,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _cli_suite(monkeypatch, project, fake_suite)
    fake_suite.run_tests = False
    runner_faults.infra_on = {1}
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
    assert result.exit_code == 1, result.output
    assert "Tests cannot run" in result.output
    assert "faberflow run --resume" in result.output
    assert "faberflow doctor -s cli-infra" in result.output
    result = runner.invoke(app, ["run", "--resume"])
    assert result.exit_code == 0, result.output
    assert "Session cli-infra finished" in result.output
    assert offered == ["resume", "abort", "suspend"]
    assert asked[2] == "Action for t-add (build=0 review=0):"


def test_resume_all_continues_every_environment_blocked_task(
    project: ProjectPaths,
    fake_suite,
    runner_faults,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _cli_suite(monkeypatch, project, fake_suite)
    fake_suite.run_tests = False
    fake_suite.ops = ("add", "mul")
    fake_suite.disjoint = True
    fake_suite.register_in_registry = False
    runner_faults.infra_on = {1}
    halted = threading.Event()
    halt = HaltRegistry.halt

    def signalling_halt(
        self, session_id: str, reason: str, task_id: str = ""
    ) -> None:
        halt(self, session_id, reason, task_id)
        halted.set()

    monkeypatch.setattr(HaltRegistry, "halt", signalling_halt)
    original_builder = fake_suite.builder

    def build(task, contracts, plan, feedback, config, audit=None):
        if task.task_id == "t-mul":
            # Let t-add fail first so t-mul stops at its next agent call.
            assert halted.wait(30)
        return original_builder(task, contracts, plan, feedback, config, audit)

    fake_suite.builder = build
    asked_choices: list[str] = []
    _scripted_questionary(
        monkeypatch,
        {
            "Approve the task plan?": "approve",
            "Select a blocked task:": lambda choices: (
                asked_choices.extend(c.title for c in choices),
                choices[0].value,
            )[1],
            "Approve integration?": "approve",
        },
    )
    result = runner.invoke(app, ["run", "-s", "cli-all", "-o", "Add"])
    assert result.exit_code == 1, result.output
    assert "Tests cannot run" in result.output

    result = runner.invoke(app, ["run", "--resume"])
    assert result.exit_code == 0, result.output
    assert asked_choices[0].startswith("Resume all 2 tasks")
    assert "Session cli-all finished" in result.output


def test_environment_block_report_survives_markup_in_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sink = io.StringIO()
    monkeypatch.setattr(cli, "console", Console(file=sink, width=120))
    state = MasterState.model_construct(
        tasks={
            "t-add": TaskRecord(
                task_id="t-add",
                status=TaskStatus.BLOCKED,
                recovery=RecoveryKind.INFRA,
                error="[/oops] [notice] pytest is missing",
            ),
            "t-mul": TaskRecord(
                task_id="t-mul",
                status=TaskStatus.BLOCKED,
                recovery=RecoveryKind.HALTED,
            ),
        }
    )
    cli._report_environment_block(state, "cli-markup")
    output = sink.getvalue()
    assert "[/oops] [notice] pytest is missing" in output
    assert "t-mul" in output
    assert "faberflow doctor -s cli-markup" in output


def test_plan_view_shows_module_metadata_literally(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sink = io.StringIO()
    monkeypatch.setattr(cli, "console", Console(file=sink, width=160))
    stub = SymbolStub(
        symbol="f",
        code="def f(x: list[int]) -> None:\n    raise NotImplementedError",
    )
    plan = ArchitecturePlan.model_construct(
        overview="o",
        contracts=[
            ModuleContract(
                module_path="pkg/__init__.py",
                doc="Facade [bold]x[/].",
                imports=["from pkg.client import Client"],
                exports=["Client"],
            ),
            ModuleContract(module_path="pkg/empty.py"),
            ModuleContract(module_path="pkg/api.py", symbols=[stub]),
        ],
        tasks=[],
    )
    cli._render_plan(MasterState.model_construct(plan=plan))
    output = sink.getvalue()
    assert "Facade [bold]x[/]." in output
    assert "import: from pkg.client import Client" in output
    assert "exports: Client" in output
    assert "pkg/empty.py" in output and "(empty)" in output
    assert "def f(x: list[int]) -> None:" in output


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
    assert offered == ["retry", "abort", "suspend"]
    assert asked[:2] == ["Retry planning?", "Approve the task plan?"]


@pytest.mark.parametrize(
    ("interrupt", "recovery", "actions"),
    [
        (False, None, ["retry", "abort"]),
        # Checks that used up their retries may stem from the plan.
        (True, None, ["resume", "retry", "replan", "sync-base", "abort"]),
        (True, RecoveryKind.INFRA, ["resume", "abort"]),
        (
            True,
            RecoveryKind.TEST_MUTATION,
            ["resume", "retry", "sync-base", "abort"],
        ),
        (True, RecoveryKind.UNCERTAIN_OPERATION, ["retry", "abort"]),
        (True, RecoveryKind.DEPENDENCY_MERGE, ["resume", "abort"]),
        (True, RecoveryKind.PROVIDER_REJECTED, ["retry", "abort"]),
        # A roadblock or an inconclusive review is a human's call either way;
        # a roadblock may also need the plan revised.
        (
            True,
            RecoveryKind.ENVIRONMENT_ROADBLOCK,
            ["resume", "retry", "replan", "sync-base", "abort"],
        ),
        (
            True,
            RecoveryKind.PLAN_ROADBLOCK,
            ["resume", "retry", "replan", "sync-base", "abort"],
        ),
        (
            True,
            RecoveryKind.REVIEW_EXHAUSTED,
            ["resume", "retry", "sync-base", "abort"],
        ),
    ],
)
def test_blocked_task_actions(
    interrupt: bool, recovery: RecoveryKind | None, actions: list[str]
) -> None:
    blocked = BlockedTask("t", "s:task:t", "n", interrupt, "", "", recovery)
    assert blocked.actions == actions


def test_blocked_choice_title_is_single_line() -> None:
    reason = "Automatic test repair was rejected.\n\nIndependent review:\n" + (
        "x" * 200
    )
    blocked = BlockedTask("t", "s:task:t", "gate", True, reason, "")
    (choice,) = cli._blocked_choices([blocked], [])
    assert "\n" not in choice.title
    assert choice.title.startswith(
        "t · gate · Automatic test repair was rejected. Independent review:"
    )


def test_invalid_state_reports_the_validation_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from faberflow.state import TDDTaskState

    with pytest.raises(typer.Exit), cli._cli_errors():
        TDDTaskState.model_validate(
            {
                "session_id": "s",
                "task": {
                    "task_id": "t",
                    "title": "t",
                    "description": "d",
                    "mutates_modules": ["a.py"],
                    "test_files": ["tests/test_a.py"],
                },
                "worktree_path": "/w",
                "branch": "b",
                "recovery_budget": {},
            }
        )
    assert "recovery_budget" in capsys.readouterr().out
