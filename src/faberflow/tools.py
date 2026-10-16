"""Worktree-scoped agent tools; paths resolve against the worktree path."""

from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path, PurePosixPath
from typing import Any

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, tool

from faberflow.drivers import LanguageDriver, get_driver
from faberflow.execution import run_bounded
from faberflow.policy import AccessPolicy

WORKTREE_KEY = "worktree_path"
LANGUAGE_KEY = "language"
FORMATTER_KEY = "formatter"
POLICY_KEY = "access_policy"

MAX_READ_BYTES = 256_000
MAX_SEARCH_LINES = 200
MAX_SEARCH_BYTES = 1024 * 1024
MAX_ARG_CHARS = 48
# Runtime state and local secrets are never exposed to agents.
_UNREADABLE_DIRS = frozenset({".git", ".faberflow"})

TOOL_EMOJI: dict[str, str] = {
    "read_file": "📖",
    "search_codebase": "🔍",
    "inspect_ast_exports": "🔎",
    "replace_ast_node": "🔧",
    "insert_ast_node": "➕",
    "upsert_module_statement": "✏️",
    "add_import": "📥",
    "write_whole_file": "📝",
}


def _clip(value: object, limit: int = MAX_ARG_CHARS) -> str:
    text = str(value).replace("\n", " ").strip()
    if len(text) <= limit:
        return text
    return text[: limit - 1] + "…"


def describe_tool_call(
    tool_name: str, args: Mapping[str, Any] | None = None
) -> str:
    """Format a concise emoji + summary of an agent tool invocation."""
    params = args or {}
    emoji = TOOL_EMOJI.get(tool_name, "🛠️")
    filepath = _clip(params.get("filepath", ""))
    match tool_name:
        case "read_file" if filepath:
            detail = f"Reading {filepath}"
        case "search_codebase":
            query = _clip(params.get("query", ""))
            detail = (
                f"Searching codebase ({query!r})"
                if query
                else "Searching codebase"
            )
        case "inspect_ast_exports" if filepath:
            detail = f"Inspecting AST exports ({filepath})"
        case "replace_ast_node":
            target = _clip(params.get("target_identifier", ""))
            parent = _clip(params.get("parent_class", ""))
            symbol = f"{parent}.{target}" if parent and target else target
            if symbol and filepath:
                detail = f"Replacing {symbol} in {filepath}"
            elif filepath:
                detail = f"Replacing AST node in {filepath}"
            else:
                detail = "Replacing AST node"
        case "insert_ast_node":
            target_cls = _clip(params.get("target_class", ""))
            if target_cls and filepath:
                detail = f"Inserting into {target_cls} in {filepath}"
            elif filepath:
                detail = f"Inserting AST node in {filepath}"
            else:
                detail = "Inserting AST node"
        case "upsert_module_statement":
            var = _clip(params.get("variable_name", ""))
            if var and filepath:
                detail = f"Updating {var} in {filepath}"
            elif filepath:
                detail = f"Updating statement in {filepath}"
            else:
                detail = "Updating module statement"
        case "add_import" if filepath:
            detail = f"Adding import to {filepath}"
        case "write_whole_file" if filepath:
            detail = f"Writing {filepath}"
        case _:
            detail = f"Running {tool_name}"
    return f"{emoji} {detail}"


class PathSecurityError(PermissionError):
    pass


class WriteRestrictedError(PermissionError):
    pass


def _unreadable(rel: str) -> bool:
    parts = PurePosixPath(rel).parts
    return bool(set(parts) & _UNREADABLE_DIRS) or any(
        p == ".env" or p.startswith(".env.") for p in parts
    )


@dataclass(frozen=True)
class ToolRuntime:
    root: Path
    driver: LanguageDriver
    policy: AccessPolicy | None = None

    def resolve(self, filepath: str) -> Path:
        if not filepath or "\x00" in filepath:
            raise PathSecurityError("empty or invalid path")
        candidate = (self.root / filepath).resolve()
        if candidate != self.root and not candidate.is_relative_to(self.root):
            raise PathSecurityError(
                f"path {filepath!r} escapes the active worktree boundary"
            )
        rel = candidate.relative_to(self.root).as_posix()
        if ".git" in PurePosixPath(rel).parts:
            raise PathSecurityError("access to git metadata is not permitted")
        if _unreadable(rel):
            raise PathSecurityError(f"{rel} is not accessible to agents")
        return candidate

    def writable(self, filepath: str) -> Path:
        """Resolve a write target the trusted policy allows, without aliases."""
        path = self.resolve(filepath)
        rel = self.rel(path)
        lexical = PurePosixPath(os.path.normpath(filepath)).as_posix()
        if lexical != rel:
            raise PathSecurityError(
                f"{filepath!r} reaches {rel!r} through a symlink"
            )
        if self.policy is None or not self.policy.can_write(rel):
            role = self.policy.role if self.policy else "this agent"
            raise WriteRestrictedError(f"{role} may not modify {rel}")
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise PathSecurityError(f"{rel} is not a regular file")
        if path.exists() and path.stat().st_nlink > 1:
            raise PathSecurityError(f"{rel} is hard-linked elsewhere")
        return path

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
    policy = configurable.get(POLICY_KEY)
    if policy is not None and not isinstance(policy, AccessPolicy):
        raise PathSecurityError("invalid access policy")
    return ToolRuntime(root, driver, policy)


def _read(rt: ToolRuntime, filepath: str) -> tuple[Path, str]:
    path = rt.resolve(filepath)
    return path, _read_path(path, filepath)


def _read_path(path: Path, filepath: str) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"{filepath} does not exist")
    if path.stat().st_size > MAX_READ_BYTES:
        raise ValueError(
            f"{filepath} is larger than {MAX_READ_BYTES} bytes; "
            "use inspect_ast_exports"
        )
    return path.read_text(encoding="utf-8")


def _read_writable(rt: ToolRuntime, filepath: str) -> tuple[Path, str]:
    path = rt.writable(filepath)
    return path, _read_path(path, filepath)


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = path.stat().st_mode & 0o777 if path.exists() else 0o644
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _commit_source(rt: ToolRuntime, path: Path, source: str) -> None:
    rel = rt.rel(path)
    rt.driver.check_syntax(source, rel)
    formatted = rt.driver.format(source, rel, rt.root)
    rt.driver.check_syntax(formatted, rel)
    _atomic_write(path, formatted)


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
    proc = run_bounded(
        [
            rg,
            "--line-number",
            "--no-heading",
            "--color=never",
            "--max-count=20",
            "--max-columns=240",
            "--glob=!.git",
            "--glob=!.faberflow",
            "--glob=!.env",
            "--glob=!.env.*",
            "-e",
            query,
            ".",
        ],
        rt.root,
        timeout=60,
        max_output_bytes=MAX_SEARCH_BYTES,
    )
    if proc.timed_out:
        raise RuntimeError("search timed out; narrow the query")
    if proc.returncode == 1 and not proc.stdout:
        return "[no matches]"
    if proc.returncode not in (0, 1) and not proc.output_limited:
        raise RuntimeError(proc.stderr.strip() or "ripgrep failed")
    lines = [line.removeprefix("./") for line in proc.stdout.splitlines()]
    if proc.output_limited and lines:
        lines = [*lines[:-1], "[truncated: output limit reached]"]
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
    path, source = _read_writable(rt, filepath)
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
    path, source = _read_writable(rt, filepath)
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
    path, source = _read_writable(rt, filepath)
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
    path, source = _read_writable(rt, filepath)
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

    Allowed for new files and for files your role owns outright (tests,
    documentation). Edit existing source files with the AST tools.
    """
    rt = runtime_from_config(config)
    path = rt.writable(filepath)
    rel = rt.rel(path)
    whole_file_ok = not rt.driver.handles(rel) or rt.driver.is_test_file(rel)
    if path.exists() and not whole_file_ok:
        raise WriteRestrictedError(
            f"{rel} is an existing source file; use "
            "replace_ast_node/insert_ast_node/upsert_module_statement"
        )
    if rt.driver.handles(rel):
        rt.driver.check_syntax(content, rel)
        content = rt.driver.format(content, rel, rt.root)
        rt.driver.check_syntax(content, rel)
    _atomic_write(path, content)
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

_READERS = ("read_file", "search_codebase", "inspect_ast_exports")

TOOL_ACCESS: dict[Role, frozenset[str]] = {
    Role.ARCHITECT: frozenset(_READERS),
    Role.PHASE_RED: frozenset({*_READERS, "write_whole_file"}),
    Role.PHASE_GREEN: frozenset(ALL_TOOLS),
    Role.SYNTAX_RECOVERY: frozenset({"read_file", *_MUTATORS}),
    Role.RECONCILIATION: frozenset({*_READERS, *_MUTATORS}),
    Role.TECH_WRITER: frozenset({"read_file", "write_whole_file"}),
}


def tools_for(role: Role) -> list[BaseTool]:
    allowed = TOOL_ACCESS[role]
    return [t for name, t in ALL_TOOLS.items() if name in allowed]
