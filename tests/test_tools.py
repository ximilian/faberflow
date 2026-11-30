from __future__ import annotations

import os
from pathlib import Path

import pytest
from langchain_core.runnables import RunnableConfig

from faberflow.drivers import ASTParseError
from faberflow.policy import AccessPolicy
from faberflow.scratchpad import MAX_SECTION_CHARS, Scratchpad
from faberflow.state import TechnicalTask
from faberflow.tools import (
    ALL_TOOLS,
    RUN_TESTS_KEY,
    SCRATCHPAD_KEY,
    TOOL_ACCESS,
    PathSecurityError,
    Role,
    WriteRestrictedError,
    runtime_from_config,
    tools_for,
)
from tests.conftest import invoke_tool


@pytest.fixture
def worktree(tmp_path: Path) -> Path:
    root = tmp_path / "wt"
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "mod.py").write_text(
        '"""Module."""\n\n\ndef foo(x: int) -> int:\n    return x\n'
    )
    (root / ".git").write_text("gitdir: elsewhere\n")
    (tmp_path / "secret.txt").write_text("top secret")
    return root


@pytest.fixture
def cfg(worktree: Path, tool_config_for):
    return tool_config_for(
        worktree,
        writable=("pkg/mod.py", "pkg/new.py", "pkg/broken.py"),
        docs=True,
    )


@pytest.mark.parametrize(
    "path",
    [
        "../secret.txt",
        "/etc/passwd",
        "pkg/../../secret.txt",
        ".git",
        "",
        "a\x00b",
    ],
)
def test_path_traversal_is_rejected(cfg, path: str) -> None:
    with pytest.raises(PathSecurityError):
        invoke_tool("read_file", cfg, filepath=path)


def test_symlink_escape_is_rejected(worktree: Path, cfg) -> None:
    os.symlink(worktree.parent / "secret.txt", worktree / "link.txt")
    with pytest.raises(PathSecurityError):
        invoke_tool("read_file", cfg, filepath="link.txt")


def test_missing_worktree_config_is_rejected() -> None:
    with pytest.raises(PathSecurityError):
        runtime_from_config({"configurable": {}})


def test_read_and_inspect(cfg) -> None:
    assert "return x" in invoke_tool("read_file", cfg, filepath="pkg/mod.py")
    sliced = invoke_tool(
        "read_file", cfg, filepath="pkg/mod.py", start_line=4, end_line=5
    )
    assert sliced == "4: def foo(x: int) -> int:\n5:     return x"
    assert (
        invoke_tool(
            "read_file", cfg, filepath="pkg/mod.py", start_line=99, end_line=100
        )
        == ""
    )
    exports = invoke_tool("inspect_ast_exports", cfg, filepath="pkg/mod.py")
    assert "def foo(x: int) -> int:" in exports
    assert "return x" not in exports


def test_search_codebase(cfg) -> None:
    out = invoke_tool("search_codebase", cfg, query=r"def \w+")
    assert "pkg/mod.py:4:def foo" in out
    assert (
        invoke_tool("search_codebase", cfg, query="zzz_nomatch")
        == "[no matches]"
    )


def test_search_codebase_scopes_to_a_path(cfg) -> None:
    out = invoke_tool("search_codebase", cfg, query="def foo", path="pkg")
    assert "pkg/mod.py:4:def foo" in out
    with pytest.raises(FileNotFoundError):
        invoke_tool("search_codebase", cfg, query="def foo", path="nope")


def test_search_codebase_reaches_installed_dependencies(
    worktree: Path, cfg
) -> None:
    """A plain search skips hidden, git-ignored trees; a dependency search must not.

    Without this, every third-party API lookup answers "[no matches]" and the
    agent crawls site-packages one file at a time until it runs out of calls.
    """
    site = worktree / ".venv" / "lib" / "python3.14" / "site-packages" / "lib"
    site.mkdir(parents=True)
    (site / "widgets.py").write_text("class ListView:\n    pass\n")
    (worktree / ".gitignore").write_text(".venv/\n")

    assert (
        invoke_tool("search_codebase", cfg, query="class ListView")
        == "[no matches]"
    )
    out = invoke_tool(
        "search_codebase",
        cfg,
        query="class ListView",
        path=".venv/lib/python3.14/site-packages/lib",
    )
    assert "widgets.py:1:class ListView" in out


def test_dependencies_fall_back_to_the_reference_worktree(
    worktree: Path, tmp_path: Path, tool_config_for
) -> None:
    """A fresh recovery worktree has no `.venv`; reads use the live one."""
    live = tmp_path / "live"
    site = live / ".venv" / "lib" / "python3.14" / "site-packages" / "lib"
    site.mkdir(parents=True)
    (site / "widgets.py").write_text("class ListView:\n    pass\n")
    (live / "pkg").mkdir()
    (live / "pkg" / "only_live.py").write_text("x = 1\n")
    cfg = tool_config_for(worktree)
    cfg["configurable"]["dependency_root"] = str(live)
    dep = ".venv/lib/python3.14/site-packages/lib"

    out = invoke_tool("search_codebase", cfg, query="class ListView", path=dep)
    assert "widgets.py:1:class ListView" in out
    assert "class ListView" in invoke_tool(
        "read_file", cfg, filepath=f"{dep}/widgets.py"
    )
    # Only dependency trees fall back; other live files stay invisible.
    with pytest.raises(FileNotFoundError):
        invoke_tool("read_file", cfg, filepath="pkg/only_live.py")
    with pytest.raises(PathSecurityError):
        invoke_tool("read_file", cfg, filepath=".venv/../../secret.txt")


def test_runtime_tool_config_defaults_dependency_root_for_task_worktrees(
    project, fake_suite, tmp_path: Path
) -> None:
    """Task worktrees without `.venv` inherit the project root's `.venv`."""
    from faberflow.config import FaberflowConfig
    from faberflow.graph.runtime import Runtime
    from faberflow.policy import AccessPolicy

    runtime = Runtime(project, FaberflowConfig(), fake_suite)
    root = runtime.paths.root
    site = root / ".venv" / "lib" / "python3.14" / "site-packages" / "textual"
    site.mkdir(parents=True)
    (site / "app.py").write_text("class App:\n    _notifications = ()\n")
    task_wt = tmp_path / "task-wt"
    task_wt.mkdir()
    policy = AccessPolicy.for_paths("builder", ("tests/test_ui.py",))

    root_cfg = runtime.tool_config(root, policy)
    assert root_cfg["configurable"]["dependency_root"] is None

    task_cfg = runtime.tool_config(task_wt, policy)
    assert task_cfg["configurable"]["dependency_root"] == str(root)
    dep = ".venv/lib/python3.14/site-packages/textual/app.py"
    out = invoke_tool(
        "search_codebase", task_cfg, query="_notifications", path=dep
    )
    assert "2:    _notifications = ()" in out
    assert "class App:" in invoke_tool("read_file", task_cfg, filepath=dep)


@pytest.mark.usefixtures("runtime_secrets")
def test_dependency_search_still_hides_runtime_paths(
    worktree: Path, tool_config_for
) -> None:
    """`--no-ignore` must not expose secrets that happen to sit in a dependency."""
    site = worktree / ".venv" / "lib" / "python3.14" / "site-packages" / "lib"
    site.mkdir(parents=True)
    (site / "mod.py").write_text("TOKEN = 'abc'\n")
    (site / ".env").write_text("TOKEN=abc\n")
    out = invoke_tool(
        "search_codebase",
        tool_config_for(worktree),
        query="TOKEN",
        path=".venv/lib/python3.14/site-packages/lib",
    )
    assert ".env" not in out
    assert "mod.py:1:TOKEN" in out


def test_ast_mutation_tools_format_and_validate(worktree: Path, cfg) -> None:
    replaced = invoke_tool(
        "replace_ast_node",
        cfg,
        filepath="pkg/mod.py",
        target_identifier="foo",
        new_code="def foo(x: int) -> int:\n    return x*2",
    )
    # The formatted result comes back so the agent need not re-read it.
    assert replaced.startswith("Replaced foo in pkg/mod.py\n")
    assert "Current pkg/mod.py:" in replaced and "return x * 2" in replaced
    invoke_tool(
        "insert_ast_node",
        cfg,
        filepath="pkg/mod.py",
        new_code="def bar():\n  return 1",
    )
    invoke_tool(
        "upsert_module_statement",
        cfg,
        filepath="pkg/mod.py",
        statement_type="constant",
        variable_name="LIMIT",
        statement_code="LIMIT = 10",
    )
    invoke_tool(
        "add_import", cfg, filepath="pkg/mod.py", import_statement="import os"
    )
    assert "already present" in invoke_tool(
        "add_import", cfg, filepath="pkg/mod.py", import_statement="import os"
    )
    source = (worktree / "pkg" / "mod.py").read_text()
    assert "return x * 2" in source  # ruff formatted
    assert "def bar():\n    return 1" in source
    assert "LIMIT = 10" in source
    assert (
        source.index("import os")
        < source.index("LIMIT = 10")
        < source.index("def foo")
    )


def test_ast_tools_reject_invalid_code(worktree: Path, cfg) -> None:
    before = (worktree / "pkg" / "mod.py").read_text()
    with pytest.raises(ASTParseError):
        invoke_tool(
            "replace_ast_node",
            cfg,
            filepath="pkg/mod.py",
            target_identifier="foo",
            new_code="def foo(:\n",
        )
    assert (worktree / "pkg" / "mod.py").read_text() == before


def test_write_whole_file_rewrites_only_writable_files(
    worktree: Path, cfg, tool_config_for
) -> None:
    assert "Wrote pkg/mod.py" in invoke_tool(
        "write_whole_file", cfg, filepath="pkg/mod.py", content="x=2\n"
    )
    assert (worktree / "pkg" / "mod.py").read_text() == "x = 2\n"
    read_only = tool_config_for(worktree, writable=())
    with pytest.raises(WriteRestrictedError):
        invoke_tool(
            "write_whole_file",
            read_only,
            filepath="pkg/mod.py",
            content="x = 1\n",
        )
    assert "Wrote" in invoke_tool(
        "write_whole_file", cfg, filepath="pkg/new.py", content="x=1\n"
    )
    assert (worktree / "pkg" / "new.py").read_text() == "x = 1\n"
    test_cfg = tool_config_for(worktree, writable=("tests/test_mod.py",))
    invoke_tool(
        "write_whole_file",
        test_cfg,
        filepath="tests/test_mod.py",
        content="def test_x():\n    assert 1\n",
    )
    invoke_tool(
        "write_whole_file",
        test_cfg,
        filepath="tests/test_mod.py",
        content="def test_x():\n    assert 2\n",
    )
    invoke_tool(
        "write_whole_file",
        cfg,
        filepath="docs/architecture.md",
        content="# A\n",
    )
    invoke_tool(
        "write_whole_file",
        cfg,
        filepath="docs/architecture.md",
        content="# B\n",
    )
    assert (worktree / "docs" / "architecture.md").read_text() == "# B\n"
    with pytest.raises(ASTParseError):
        invoke_tool(
            "write_whole_file",
            cfg,
            filepath="pkg/broken.py",
            content="def x(:\n",
        )


_MUTATIONS = {
    "replace_ast_node": {
        "target_identifier": "foo",
        "new_code": "def foo(x: int) -> int:\n    return 0\n",
    },
    "insert_ast_node": {"new_code": "def bar():\n    return 1\n"},
    "upsert_module_statement": {
        "statement_type": "constant",
        "variable_name": "X",
        "statement_code": "X = 1",
    },
    "add_import": {"import_statement": "import os"},
    "write_whole_file": {"content": "x = 1\n"},
}


@pytest.mark.parametrize("tool_name", sorted(_MUTATIONS))
def test_every_mutator_fails_closed(
    worktree: Path, tool_config_for, tool_name: str
) -> None:
    before = (worktree / "pkg" / "mod.py").read_text()
    for config in (
        tool_config_for(worktree),  # no policy at all
        tool_config_for(worktree, writable=("pkg/other.py",)),
    ):
        with pytest.raises(WriteRestrictedError):
            invoke_tool(
                tool_name,
                config,
                filepath="pkg/mod.py",
                **_MUTATIONS[tool_name],
            )
    assert (worktree / "pkg" / "mod.py").read_text() == before


def test_policy_cannot_be_spoofed(worktree: Path) -> None:
    config = {
        "configurable": {
            "worktree_path": str(worktree),
            "access_policy": {"writable": ["pkg/mod.py"]},
        }
    }
    with pytest.raises(PathSecurityError, match="invalid access policy"):
        invoke_tool("read_file", config, filepath="pkg/mod.py")


@pytest.mark.parametrize(
    ("tool_name", "kwargs", "match"),
    [
        (
            "write_whole_file",
            {"filepath": "alias.py", "content": ""},
            "symlink",
        ),
        (
            "add_import",
            {"filepath": "pkg/mod.py", "import_statement": "import os"},
            "hard-linked",
        ),
    ],
    ids=["symlink", "hardlink"],
)
def test_writes_reject_symlink_and_hardlink_aliases(
    worktree: Path,
    tool_config_for,
    tool_name: str,
    kwargs: dict[str, str],
    match: str,
) -> None:
    (worktree / "alias.py").symlink_to(worktree / "pkg" / "mod.py")
    os.link(worktree / "pkg" / "mod.py", worktree.parent / "outside.py")
    config = tool_config_for(worktree, writable=("pkg/mod.py", "alias.py"))
    with pytest.raises(PathSecurityError, match=match):
        invoke_tool(tool_name, config, **kwargs)


@pytest.mark.parametrize("rel", ["pyproject.toml", ".github/ci.yml"])
def test_protected_paths_are_not_writable(
    worktree: Path, tool_config_for, rel: str
) -> None:
    config = tool_config_for(
        worktree, writable=("pyproject.toml", ".github/ci.yml")
    )
    with pytest.raises(WriteRestrictedError):
        invoke_tool("write_whole_file", config, filepath=rel, content="")


@pytest.fixture
def runtime_secrets(worktree: Path) -> None:
    (worktree / ".faberflow").mkdir()
    (worktree / ".faberflow" / "config.yaml").write_text("secret: 1\n")
    (worktree / ".env").write_text("TOKEN=abc\n")


@pytest.mark.usefixtures("runtime_secrets")
@pytest.mark.parametrize("rel", [".faberflow/config.yaml", ".env"])
def test_runtime_paths_are_not_readable(
    tool_config_for, worktree: Path, rel: str
) -> None:
    with pytest.raises(PathSecurityError):
        invoke_tool("read_file", tool_config_for(worktree), filepath=rel)


@pytest.mark.usefixtures("runtime_secrets")
def test_search_skips_runtime_paths(worktree: Path, tool_config_for) -> None:
    out = invoke_tool(
        "search_codebase", tool_config_for(worktree), query="secret|TOKEN"
    )
    assert out == "[no matches]"


EXPECTED_MATRIX = {
    "read_file": {
        Role.ARCHITECT,
        Role.BUILDER,
        Role.RECONCILIATION,
        Role.TECH_WRITER,
        Role.TASK_REVIEW,
        Role.TEST_PLANNER,
    },
    "search_codebase": {
        Role.ARCHITECT,
        Role.BUILDER,
        Role.RECONCILIATION,
        Role.TASK_REVIEW,
        Role.TEST_PLANNER,
    },
    "inspect_ast_exports": {
        Role.ARCHITECT,
        Role.BUILDER,
        Role.RECONCILIATION,
        Role.TASK_REVIEW,
        Role.TEST_PLANNER,
    },
    "replace_ast_node": {Role.BUILDER, Role.RECONCILIATION},
    "insert_ast_node": {Role.BUILDER, Role.RECONCILIATION},
    "upsert_module_statement": {Role.BUILDER, Role.RECONCILIATION},
    "add_import": {Role.BUILDER, Role.RECONCILIATION},
    "write_whole_file": {
        Role.BUILDER,
        Role.RECONCILIATION,
        Role.TECH_WRITER,
    },
    # Bound to one task's tests and scratchpad: only its builder has them.
    "run_tests": {Role.BUILDER},
    "read_scratchpad": {Role.BUILDER},
    "update_scratchpad": {Role.BUILDER},
    "report_roadblock": {Role.BUILDER},
}


@pytest.mark.parametrize(("tool_name", "roles"), EXPECTED_MATRIX.items())
def test_tool_access_matrix_matches_spec(
    tool_name: str, roles: set[Role]
) -> None:
    actual = {
        role for role, allowed in TOOL_ACCESS.items() if tool_name in allowed
    }
    assert actual == roles


def test_tool_registry_matches_spec() -> None:
    assert set(ALL_TOOLS) == set(EXPECTED_MATRIX)
    assert {t.name for t in tools_for(Role.TECH_WRITER)} == {
        "read_file",
        "write_whole_file",
    }


@pytest.mark.parametrize("tool_name", sorted(ALL_TOOLS))
def test_tool_schemas_hide_runnable_config(tool_name: str) -> None:
    assert "config" not in ALL_TOOLS[tool_name].args


@pytest.fixture
def builder_cfg(worktree: Path, tmp_path: Path) -> RunnableConfig:
    (worktree / "tests").mkdir(exist_ok=True)
    calls: list[list[str] | None] = []

    def run(files: list[str] | None) -> str:
        calls.append(files)
        return "Outcome: passed"

    return {
        "configurable": {
            "worktree_path": str(worktree),
            "language": "python",
            "access_policy": AccessPolicy.for_task(
                "builder",
                TechnicalTask(
                    task_id="t-one",
                    title="One",
                    description="Implement the one module",
                    mutates_modules=["pkg/mod.py"],
                    test_files=["tests/test_mod.py"],
                ),
            ),
            SCRATCHPAD_KEY: str(tmp_path / "logs" / "t-one.scratchpad.md"),
            RUN_TESTS_KEY: run,
            "calls": calls,
        }
    }


def test_the_builder_writes_both_its_tests_and_its_modules(
    builder_cfg, worktree: Path
) -> None:
    invoke_tool(
        "write_whole_file",
        builder_cfg,
        filepath="tests/test_mod.py",
        content="def test_one():\n    assert 1 == 1\n",
    )
    invoke_tool(
        "write_whole_file",
        builder_cfg,
        filepath="pkg/mod.py",
        content="def foo(x: int) -> int:\n    return x + 1\n",
    )
    assert (worktree / "tests" / "test_mod.py").is_file()
    assert "x + 1" in (worktree / "pkg" / "mod.py").read_text()


def test_the_builder_cannot_write_other_files(builder_cfg) -> None:
    for path in ("pkg/other.py", "tests/test_other.py", "pyproject.toml"):
        with pytest.raises(WriteRestrictedError):
            invoke_tool(
                "write_whole_file",
                builder_cfg,
                filepath=path,
                content="x = 1\n",
            )


def test_run_tests_calls_the_graph_supplied_runner(builder_cfg) -> None:
    assert invoke_tool("run_tests", builder_cfg) == "Outcome: passed"
    invoke_tool("run_tests", builder_cfg, files=["tests/test_mod.py"])
    assert builder_cfg["configurable"]["calls"] == [
        None,
        ["tests/test_mod.py"],
    ]


def test_run_tests_needs_a_graph_supplied_runner(cfg) -> None:
    with pytest.raises(PathSecurityError):
        invoke_tool("run_tests", cfg)


def test_scratchpad_tools_round_trip_and_persist(
    builder_cfg, tmp_path: Path
) -> None:
    out = invoke_tool(
        "update_scratchpad",
        builder_cfg,
        section="progress",
        content="batch 1: red",
    )
    assert out.startswith("Updated progress")
    invoke_tool(
        "update_scratchpad",
        builder_cfg,
        section="progress",
        content="batch 1: green",
    )
    shown = invoke_tool("read_scratchpad", builder_cfg)
    assert "batch 1: red\nbatch 1: green" in shown
    assert (tmp_path / "logs" / "t-one.scratchpad.md").is_file()

    invoke_tool(
        "update_scratchpad",
        builder_cfg,
        section="progress",
        content="batch 1: done",
        mode="replace",
    )
    assert "batch 1: red" not in invoke_tool("read_scratchpad", builder_cfg)


@pytest.mark.parametrize(
    ("section", "mode", "match"),
    [
        ("tests", "append", "unknown section"),
        ("progress", "overwrite", "mode must be"),
    ],
)
def test_scratchpad_update_rejects_bad_arguments(
    builder_cfg, section: str, mode: str, match: str
) -> None:
    with pytest.raises(Exception, match=match):
        invoke_tool(
            "update_scratchpad",
            builder_cfg,
            section=section,
            content="x",
            mode=mode,
        )


def test_scratchpad_sections_are_size_limited(builder_cfg) -> None:
    with pytest.raises(Exception, match="rewrite it shorter"):
        invoke_tool(
            "update_scratchpad",
            builder_cfg,
            section="decisions",
            content="x" * (MAX_SECTION_CHARS + 1),
        )


def test_scratchpad_tools_need_a_trusted_location(cfg) -> None:
    with pytest.raises(PathSecurityError):
        invoke_tool("read_scratchpad", cfg)


def test_report_roadblock_records_for_the_graph(
    builder_cfg, tmp_path: Path
) -> None:
    out = invoke_tool(
        "report_roadblock",
        builder_cfg,
        kind="environment",
        details="conftest imports a removed module",
        attempts="stubbed the import",
    )
    assert "Roadblock recorded" in out
    pad = Scratchpad(tmp_path / "logs" / "t-one.scratchpad.md")
    report = pad.roadblock()
    assert report is not None
    assert (report.kind, report.attempts) == (
        "environment",
        "stubbed the import",
    )
    assert "[environment] conftest imports" in pad.sections()["roadblocks"]


def test_report_roadblock_rejects_an_unknown_kind(builder_cfg) -> None:
    with pytest.raises(Exception, match="kind must be"):
        invoke_tool(
            "report_roadblock", builder_cfg, kind="mood", details="grumpy"
        )
