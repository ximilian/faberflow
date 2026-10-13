from __future__ import annotations

import os
from pathlib import Path

import pytest

from faberflow.drivers import ASTParseError
from faberflow.tools import (
    ALL_TOOLS,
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
    return tool_config_for(worktree)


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


def test_ast_mutation_tools_format_and_validate(worktree: Path, cfg) -> None:
    invoke_tool(
        "replace_ast_node",
        cfg,
        filepath="pkg/mod.py",
        target_identifier="foo",
        new_code="def foo(x: int) -> int:\n    return x*2",
    )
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


def test_write_whole_file_restrictions(worktree: Path, cfg) -> None:
    with pytest.raises(WriteRestrictedError):
        invoke_tool(
            "write_whole_file", cfg, filepath="pkg/mod.py", content="x = 1\n"
        )
    assert "Wrote" in invoke_tool(
        "write_whole_file", cfg, filepath="pkg/new.py", content="x=1\n"
    )
    assert (worktree / "pkg" / "new.py").read_text() == "x = 1\n"
    invoke_tool(
        "write_whole_file",
        cfg,
        filepath="tests/test_mod.py",
        content="def test_x():\n    assert 1\n",
    )
    invoke_tool(
        "write_whole_file",
        cfg,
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


EXPECTED_MATRIX = {
    "read_file": {
        Role.ARCHITECT,
        Role.PHASE_RED,
        Role.PHASE_GREEN,
        Role.SYNTAX_RECOVERY,
        Role.RECONCILIATION,
        Role.TECH_WRITER,
    },
    "search_codebase": {
        Role.ARCHITECT,
        Role.PHASE_RED,
        Role.PHASE_GREEN,
        Role.RECONCILIATION,
    },
    "inspect_ast_exports": {
        Role.ARCHITECT,
        Role.PHASE_RED,
        Role.PHASE_GREEN,
        Role.RECONCILIATION,
    },
    "replace_ast_node": {
        Role.ARCHITECT,
        Role.PHASE_GREEN,
        Role.SYNTAX_RECOVERY,
        Role.RECONCILIATION,
    },
    "insert_ast_node": {
        Role.ARCHITECT,
        Role.PHASE_GREEN,
        Role.SYNTAX_RECOVERY,
        Role.RECONCILIATION,
    },
    "upsert_module_statement": {
        Role.ARCHITECT,
        Role.PHASE_GREEN,
        Role.SYNTAX_RECOVERY,
        Role.RECONCILIATION,
    },
    "add_import": {
        Role.ARCHITECT,
        Role.PHASE_GREEN,
        Role.SYNTAX_RECOVERY,
        Role.RECONCILIATION,
    },
    "write_whole_file": {
        Role.ARCHITECT,
        Role.PHASE_RED,
        Role.PHASE_GREEN,
        Role.TECH_WRITER,
    },
}


def test_tool_access_matrix_matches_spec() -> None:
    for tool_name, roles in EXPECTED_MATRIX.items():
        actual = {
            role
            for role, allowed in TOOL_ACCESS.items()
            if tool_name in allowed
        }
        assert actual == roles, tool_name
    assert set(ALL_TOOLS) == set(EXPECTED_MATRIX)
    assert {t.name for t in tools_for(Role.TECH_WRITER)} == {
        "read_file",
        "write_whole_file",
    }


def test_tool_schemas_hide_runnable_config() -> None:
    for tool in ALL_TOOLS.values():
        assert "config" not in tool.args
