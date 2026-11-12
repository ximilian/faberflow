from __future__ import annotations

import os
import subprocess
import sys
from types import SimpleNamespace
from typing import Any, cast

import pytest
import shellingham
import typer
from typer.testing import CliRunner

from faberflow.cli import app
from faberflow.completion import (
    complete_help_topic,
    complete_session,
    complete_task,
)
from faberflow.paths import ProjectPaths

runner = CliRunner()


def _ctx(**params: Any) -> typer.Context:
    return cast(typer.Context, SimpleNamespace(params=params))


def _values(items: list[tuple[str, str]]) -> list[str]:
    return [value for value, _help in items]


@pytest.fixture
def populated(
    project: ProjectPaths, monkeypatch: pytest.MonkeyPatch
) -> ProjectPaths:
    monkeypatch.chdir(project.root)
    (project.logs_dir / "alpha").mkdir(parents=True)
    (project.logs_dir / "alpha" / "master.jsonl").write_text("")
    (project.logs_dir / "alpha" / "task_t-add.jsonl").write_text("")
    (project.logs_dir / "not valid!").mkdir()
    (project.worktrees_dir / "beta" / "t-mul").mkdir(parents=True)
    (project.worktrees_dir / "beta" / "_integration").mkdir()
    (project.worktrees_dir / "alpha" / "t-sub").mkdir(parents=True)
    project.write_current_session("alpha")
    return project


def test_complete_session_lists_logs_and_worktrees(
    populated: ProjectPaths,
) -> None:
    items = complete_session("")
    assert _values(items) == ["alpha", "beta"]
    assert dict(items)["alpha"] == "current session"
    assert _values(complete_session("b")) == ["beta"]


def test_complete_session_outside_a_project_is_empty(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    assert complete_session("") == []


def test_complete_task_defaults_to_the_current_session(
    populated: ProjectPaths,
) -> None:
    assert _values(complete_task(_ctx(), "")) == ["t-add", "t-sub"]
    assert _values(complete_task(_ctx(), "t-s")) == ["t-sub"]


def test_complete_task_follows_an_explicit_session_and_skips_internals(
    populated: ProjectPaths,
) -> None:
    assert _values(complete_task(_ctx(session="beta"), "")) == ["t-mul"]


def test_complete_task_swallows_invalid_session(
    populated: ProjectPaths,
) -> None:
    assert complete_task(_ctx(session="../x"), "") == []


def test_complete_help_topic_offers_topics_and_commands() -> None:
    from faberflow.cli import app

    root = typer.main.get_command(app)
    ctx = cast(
        typer.Context,
        SimpleNamespace(
            params={}, find_root=lambda: SimpleNamespace(command=root)
        ),
    )
    names = _values(complete_help_topic(ctx, ""))
    assert {"workflow", "reset-worktree", "roadmap", "completion"} <= set(names)
    assert len(names) == len(set(names))

    nested = cast(
        typer.Context,
        SimpleNamespace(
            params={"topic": ("roadmap",)},
            find_root=lambda: SimpleNamespace(command=root),
        ),
    )
    assert _values(complete_help_topic(nested, "r")) == ["run"]
    dead_end = cast(
        typer.Context,
        SimpleNamespace(
            params={"topic": ("workflow",)},
            find_root=lambda: SimpleNamespace(command=root),
        ),
    )
    assert complete_help_topic(dead_end, "") == []


def _shell_complete(root: ProjectPaths, line: str) -> list[str]:
    words = line.split(" ")
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from faberflow.cli import app; app(prog_name='faberflow')",
        ],
        cwd=root.root,
        env={
            **os.environ,
            "_FABERFLOW_COMPLETE": "complete_bash",
            "COMP_WORDS": line,
            "COMP_CWORD": str(len(words) - 1),
        },
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stderr == ""
    return result.stdout.splitlines()


def test_shell_completion_protocol(populated: ProjectPaths) -> None:
    assert "reset-worktree" in _shell_complete(populated, "faberflow res")
    assert _shell_complete(populated, "faberflow status -s ") == [
        "alpha",
        "beta",
    ]
    assert _shell_complete(populated, "faberflow reset-worktree ") == [
        "t-add",
        "t-sub",
    ]
    assert _shell_complete(populated, "faberflow doctor -s beta --task ") == [
        "t-mul"
    ]
    assert _shell_complete(populated, "faberflow help road") == ["roadmap"]
    assert "check" in _shell_complete(populated, "faberflow help roadmap ")
    assert _shell_complete(populated, "faberflow comp") == ["completion"]
    assert _shell_complete(populated, "faberflow completion ") == [
        "install",
        "show",
    ]


def test_completion_is_a_command_not_an_option() -> None:
    result = runner.invoke(app, ["--help"])
    assert "completion" in result.output
    assert "--install-completion" not in result.output
    assert runner.invoke(app, ["--install-completion"]).exit_code == 2


def test_completion_show_prints_the_script() -> None:
    result = runner.invoke(
        app, ["completion", "show", "bash"], prog_name="faberflow"
    )
    assert result.exit_code == 0, result.output
    assert "_FABERFLOW_COMPLETE=complete_bash" in result.output


def test_completion_install_writes_the_script(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    result = runner.invoke(
        app, ["completion", "install", "bash"], prog_name="faberflow"
    )
    assert result.exit_code == 0, result.output
    script = tmp_path / ".bash_completions" / "faberflow.sh"
    assert "_FABERFLOW_COMPLETE" in script.read_text()
    assert "restart" in result.output


def test_completion_without_a_detectable_shell_exits_2(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def undetectable() -> tuple[str, str]:
        raise shellingham.ShellDetectionFailure

    monkeypatch.setattr(shellingham, "detect_shell", undetectable)
    result = runner.invoke(app, ["completion", "show"])
    assert result.exit_code == 2
    assert "pass one" in result.output
    assert runner.invoke(app, ["completion", "show", "tcsh"]).exit_code == 2


def test_importing_the_cli_stays_light() -> None:
    heavy = (
        "langgraph",
        "langchain_core",
        "libcst",
        "questionary",
        "prompt_toolkit",
        "pydantic",
        "openai",
    )
    code = (
        "import sys, faberflow.cli;"
        f"print(sorted(m for m in {heavy!r} if m in sys.modules))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == "[]"
