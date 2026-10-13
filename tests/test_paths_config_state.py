from __future__ import annotations

from pathlib import Path

import pytest

from faberflow.config import (
    ConfigError,
    FaberflowConfig,
    default_config,
    dump_config,
    parse_config,
)
from faberflow.paths import (
    InvalidIdentifierError,
    ProjectPaths,
    integration_branch,
    parse_task_thread_id,
    task_branch,
    task_thread_id,
    validate_identifier,
)
from faberflow.state import ArchitecturePlan, InterfaceContract, TechnicalTask


@pytest.mark.parametrize("value", ["proj-alpha-001", "a", "T_1"])
def test_valid_identifiers(value: str) -> None:
    assert validate_identifier(value) == value


@pytest.mark.parametrize(
    "value", ["", "../x", "a/b", "-lead", "a:b", "x" * 65, "a b", "a%b"]
)
def test_invalid_identifiers(value: str) -> None:
    with pytest.raises(InvalidIdentifierError):
        validate_identifier(value)


def test_thread_ids_roundtrip() -> None:
    thread = task_thread_id("proj-alpha-001", "t1")
    assert thread == "proj-alpha-001:task:t1"
    assert parse_task_thread_id(thread) == ("proj-alpha-001", "t1")
    assert parse_task_thread_id("proj-alpha-001") is None


def test_branch_names() -> None:
    assert task_branch("s1", "t1") == "faberflow/s1/tasks/t1"
    assert integration_branch("s1", "ff") == "ff/s1/integration"
    # A task called `integration` must not collide with the integration branch.
    assert task_branch("s1", "integration") != integration_branch("s1")


def test_project_paths_layout(tmp_path: Path) -> None:
    paths = ProjectPaths(tmp_path)
    assert paths.state_db == tmp_path / ".faberflow" / "state.db"
    assert (
        paths.task_worktree("s", "t")
        == tmp_path / ".faberflow" / "worktrees" / "s" / "t"
    )
    assert paths.session_logs("s") == tmp_path / ".faberflow" / "logs" / "s"
    with pytest.raises(InvalidIdentifierError):
        paths.task_worktree("s", "../../etc")


def test_discover_walks_up(tmp_path: Path) -> None:
    (tmp_path / ".faberflow").mkdir()
    nested = tmp_path / "a" / "b"
    nested.mkdir(parents=True)
    assert ProjectPaths.discover(nested).root == tmp_path


def test_current_session_roundtrip(tmp_path: Path) -> None:
    paths = ProjectPaths(tmp_path)
    assert paths.read_current_session() is None
    paths.write_current_session("s-1")
    assert paths.read_current_session() == "s-1"


def test_config_roundtrip(tmp_path: Path) -> None:
    config = default_config("go", "demo")
    path = tmp_path / "config.yaml"
    path.write_text(dump_config(config))
    loaded = parse_config(path)
    assert loaded == config
    assert loaded.language.name == "go"
    assert loaded.limits.max_fan_out == 3
    assert loaded.limits.traceback_token_budget == 1500


def test_config_rejects_fan_out_above_three() -> None:
    with pytest.raises(ValueError):
        FaberflowConfig.model_validate({"limits": {"max_fan_out": 4}})


@pytest.mark.parametrize("command", ["", "{targets}", "pytest 'open"])
def test_config_rejects_unusable_test_command(command: str) -> None:
    with pytest.raises(ValueError, match="test_command"):
        FaberflowConfig.model_validate({"language": {"test_command": command}})


@pytest.mark.parametrize(
    ("content", "match"),
    [
        ("language: {name: rust}\n", "Invalid configuration"),
        ("::: not yaml :::\n  - [", "Invalid YAML"),
    ],
    ids=["bad-value", "bad-yaml"],
)
def test_config_errors_are_friendly(
    tmp_path: Path, content: str, match: str
) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(content)
    with pytest.raises(ConfigError, match=match):
        parse_config(path)


@pytest.mark.parametrize(
    "bad",
    ["/etc/passwd", "../x.py", ".git/config"],
    ids=["absolute", "traversal", "dotgit"],
)
def test_technical_task_rejects_unsafe_paths(bad: str) -> None:
    with pytest.raises(ValueError):
        TechnicalTask(
            task_id="t1",
            title="x",
            description="y",
            mutates_modules=[bad],
            test_files=["t.py"],
        )


def test_technical_task_normalizes_paths() -> None:
    task = TechnicalTask(
        task_id="t1",
        title="x",
        description="y",
        mutates_modules=["./pkg/a.py", "pkg/a.py"],
        test_files=["tests/t.py"],
    )
    assert task.mutates_modules == ["pkg/a.py"]
    assert task.locked_paths == {"pkg/a.py", "tests/t.py"}


def test_plan_rejects_duplicate_task_ids() -> None:
    task = TechnicalTask(
        task_id="t1",
        title="x",
        description="y",
        mutates_modules=["a.py"],
        test_files=["t.py"],
    )
    with pytest.raises(ValueError, match="duplicate"):
        ArchitecturePlan(overview="o", tasks=[task, task])


def test_contract_path_validation() -> None:
    with pytest.raises(ValueError):
        InterfaceContract(
            module_path="../a.py", symbol="a", stub_code="def a(): ..."
        )
