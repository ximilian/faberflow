"""Worktree-scoped agent tools; paths resolve against the worktree path."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, tool

from faberflow.drivers import LanguageDriver, get_driver

WORKTREE_KEY = "worktree_path"
LANGUAGE_KEY = "language"
FORMATTER_KEY = "formatter"

MAX_READ_BYTES = 256_000
MAX_SEARCH_LINES = 200
_FREE_WRITE_SUFFIXES = {
    ".md",
    ".yaml",
    ".yml",
    ".toml",
    ".json",
    ".ini",
    ".cfg",
    ".txt",
}


class PathSecurityError(PermissionError):
    pass


class WriteRestrictedError(PermissionError):
    pass


@dataclass(frozen=True)
class ToolRuntime:
    root: Path
    driver: LanguageDriver

    def resolve(self, filepath: str) -> Path:
        if not filepath or "\x00" in filepath:
            raise PathSecurityError("empty or invalid path")
        candidate = (self.root / filepath).resolve()
        if candidate != self.root and not candidate.is_relative_to(self.root):
            raise PathSecurityError(
                f"path {filepath!r} escapes the active worktree boundary"
            )
        if ".git" in candidate.relative_to(self.root).parts:
            raise PathSecurityError("access to git metadata is not permitted")
        return candidate

    def rel(self, path: Path) -> str:
        return path.relative_to(self.root).as_posix()


def runtime_from_config(config: RunnableConfig | None) -> ToolRuntime:
    configurable = (config or {}).get("configurable", {})
    worktree = configurable.get(WORKTREE_KEY)
    if not worktree:
        raise PathSecurityError(
            "no worktree_path configured for this tool invocation"
        )
    root = Path(worktree).resolve(strict=True)
    driver = get_driver(
        configurable.get(LANGUAGE_KEY, "python"),
        configurable.get(FORMATTER_KEY),
    )
    return ToolRuntime(root, driver)


def _read(rt: ToolRuntime, filepath: str) -> tuple[Path, str]:
    path = rt.resolve(filepath)
    if not path.is_file():
        raise FileNotFoundError(f"{filepath} does not exist")
    if path.stat().st_size > MAX_READ_BYTES:
        raise ValueError(
            f"{filepath} is larger than {MAX_READ_BYTES} bytes; "
            "use inspect_ast_exports"
        )
    return path, path.read_text(encoding="utf-8")


def _commit_source(rt: ToolRuntime, path: Path, source: str) -> None:
    rel = rt.rel(path)
    rt.driver.check_syntax(source, rel)
    path.write_text(rt.driver.format(source, rel, rt.root), encoding="utf-8")


# ------------------------------------------------------------------- tools


@tool
def read_file(filepath: str, config: RunnableConfig) -> str:
    """Read the raw content of a file inside the task worktree.

    The path is relative to the worktree root.
    """
    _, content = _read(runtime_from_config(config), filepath)
    return content


@tool
def search_codebase(query: str, config: RunnableConfig) -> str:
    """Search the task worktree with ripgrep (regex).

    Returns `path:line:text` matches.
    """
    rt = runtime_from_config(config)
    rg = shutil.which("rg")
    if rg is None:
        raise RuntimeError("ripgrep (`rg`) is not installed in the sandbox")
    proc = subprocess.run(
        [
            rg,
            "--line-number",
            "--no-heading",
            "--color=never",
            "--max-count=20",
            "--max-columns=240",
            "--glob=!.git",
            "-e",
            query,
            ".",
        ],
        cwd=rt.root,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    if proc.returncode == 1:
        return "[no matches]"
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or "ripgrep failed")
    lines = [line.removeprefix("./") for line in proc.stdout.splitlines()]
    if len(lines) > MAX_SEARCH_LINES:
        lines = [
            *lines[:MAX_SEARCH_LINES],
            f"[truncated: {len(lines) - MAX_SEARCH_LINES} more matches]",
        ]
    return "\n".join(lines)


@tool
def inspect_ast_exports(filepath: str, config: RunnableConfig) -> str:
    """List top-level declarations of a source file (no bodies).

    Includes signatures, docstrings/comments and globals.
    """
    rt = runtime_from_config(config)
    path, source = _read(rt, filepath)
    return rt.driver.inspect_exports(source, rt.rel(path))


@tool
def replace_ast_node(
    filepath: str,
    target_identifier: str,
    new_code: str,
    config: RunnableConfig,
    parent_class: str | None = None,
) -> str:
    """Replace a function, method, struct or class node.

    Use parent_class for methods (Go: receiver type).
    """
    rt = runtime_from_config(config)
    path, source = _read(rt, filepath)
    _commit_source(
        rt,
        path,
        rt.driver.replace_node(
            source, target_identifier, new_code, parent_class
        ),
    )
    scope = f"{parent_class}." if parent_class else ""
    return f"Replaced {scope}{target_identifier} in {rt.rel(path)}"


@tool
def insert_ast_node(
    filepath: str,
    new_code: str,
    config: RunnableConfig,
    target_class: str | None = None,
    position: str = "append",
) -> str:
    """Insert a class/struct method (target_class set) or top-level function.

    position: 'append', 'prepend', 'before:<name>' or 'after:<name>'.
    """
    rt = runtime_from_config(config)
    path, source = _read(rt, filepath)
    _commit_source(
        rt,
        path,
        rt.driver.insert_node(source, target_class, new_code, position),
    )
    where = target_class or "module"
    return f"Inserted code into {where} of {rt.rel(path)} ({position})"


@tool
def upsert_module_statement(
    filepath: str,
    statement_type: str,
    variable_name: str,
    statement_code: str,
    config: RunnableConfig,
) -> str:
    """Insert or update a top-level constant, variable, type alias or export.

    Example export: __all__.
    """
    rt = runtime_from_config(config)
    path, source = _read(rt, filepath)
    _commit_source(
        rt,
        path,
        rt.driver.upsert_module_statement(
            source, statement_type, variable_name, statement_code
        ),
    )
    return f"Upserted {statement_type} {variable_name} in {rt.rel(path)}"


@tool
def add_import(
    filepath: str, import_statement: str, config: RunnableConfig
) -> str:
    """Add a top-level import/package, keeping import groups sorted.

    No-op if already imported.
    """
    rt = runtime_from_config(config)
    path, source = _read(rt, filepath)
    updated = rt.driver.add_import(source, import_statement)
    if updated == source:
        return f"Import already present in {rt.rel(path)}"
    _commit_source(rt, path, updated)
    return f"Added import to {rt.rel(path)}"


@tool
def write_whole_file(
    filepath: str, content: str, config: RunnableConfig
) -> str:
    """Write a whole file.

    Allowed only for new files, tests, configs and Markdown (incl. Mermaid
    docs).
    """
    rt = runtime_from_config(config)
    path = rt.resolve(filepath)
    rel = rt.rel(path)
    if path.is_dir():
        raise IsADirectoryError(f"{rel} is a directory")
    free = path.suffix in _FREE_WRITE_SUFFIXES or rt.driver.is_test_file(rel)
    if path.exists() and not free:
        raise WriteRestrictedError(
            f"{rel} is an existing source file; use "
            "replace_ast_node/insert_ast_node/upsert_module_statement"
        )
    if rt.driver.handles(rel):
        rt.driver.check_syntax(content, rel)
        content = rt.driver.format(content, rel, rt.root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return f"Wrote {rel} ({len(content.splitlines())} lines)"


ALL_TOOLS: dict[str, BaseTool] = {
    t.name: t
    for t in (
        read_file,
        search_codebase,
        inspect_ast_exports,
        replace_ast_node,
        insert_ast_node,
        upsert_module_statement,
        add_import,
        write_whole_file,
    )
}


class Role(StrEnum):
    ARCHITECT = "architect"
    PHASE_RED = "phase_red"
    PHASE_GREEN = "phase_green"
    SYNTAX_RECOVERY = "syntax_recovery"
    RECONCILIATION = "reconciliation"
    TECH_WRITER = "tech_writer"


_MUTATORS = (
    "replace_ast_node",
    "insert_ast_node",
    "upsert_module_statement",
    "add_import",
)

TOOL_ACCESS: dict[Role, frozenset[str]] = {
    Role.ARCHITECT: frozenset(ALL_TOOLS),
    Role.PHASE_RED: frozenset(
        {
            "read_file",
            "search_codebase",
            "inspect_ast_exports",
            "write_whole_file",
        }
    ),
    Role.PHASE_GREEN: frozenset(ALL_TOOLS),
    Role.SYNTAX_RECOVERY: frozenset({"read_file", *_MUTATORS}),
    Role.RECONCILIATION: frozenset(
        {"read_file", "search_codebase", "inspect_ast_exports", *_MUTATORS}
    ),
    Role.TECH_WRITER: frozenset({"read_file", "write_whole_file"}),
}


def tools_for(role: Role) -> list[BaseTool]:
    allowed = TOOL_ACCESS[role]
    return [t for name, t in ALL_TOOLS.items() if name in allowed]
