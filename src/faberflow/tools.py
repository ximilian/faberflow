"""Worktree-scoped agent tools; paths resolve against the worktree path."""

from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path, PurePosixPath
from typing import Any

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, tool

from faberflow.drivers import LanguageDriver, get_driver
from faberflow.execution import run_bounded
from faberflow.paths import PathSecurityError, resolve_in_root
from faberflow.policy import AccessPolicy
from faberflow.scratchpad import Scratchpad
from faberflow.state import Roadblock

WORKTREE_KEY = "worktree_path"
LANGUAGE_KEY = "language"
FORMATTER_KEY = "formatter"
POLICY_KEY = "access_policy"
DEPENDENCY_ROOT_KEY = "dependency_root"
# Trusted, graph-supplied hooks behind the builder's stateful tools. The model
# only ever passes content; it never chooses where a scratchpad lives or how
# tests are run.
SCRATCHPAD_KEY = "scratchpad"
RUN_TESTS_KEY = "run_tests"

MAX_READ_BYTES = 256_000
MAX_ECHO_CHARS = 20_000
MAX_SEARCH_LINES = 200
MAX_SEARCH_BYTES = 1024 * 1024
MAX_ARG_CHARS = 48
# Installed dependencies live in hidden, git-ignored trees. ripgrep skips both
# by default, so every third-party API lookup answers "[no matches]" and the
# agent falls back to crawling site-packages one file at a time until it runs
# out of tool calls. Searching inside one of these directories opts back in.
DEPENDENCY_DIRS = frozenset(
    {".venv", "venv", "site-packages", "node_modules", "vendor"}
)


def is_dependency_path(rel: str) -> bool:
    """True when `rel` points inside an installed dependency tree."""
    return bool(set(PurePosixPath(rel).parts) & DEPENDENCY_DIRS)


TOOL_EMOJI: dict[str, str] = {
    "read_file": "📖",
    "search_codebase": "🔍",
    "inspect_ast_exports": "🔎",
    "replace_ast_node": "🔧",
    "insert_ast_node": "➕",
    "upsert_module_statement": "✏️",
    "add_import": "📥",
    "write_whole_file": "📝",
    "run_tests": "🧪",
    "read_scratchpad": "🗒️",
    "update_scratchpad": "🗒️",
    "report_roadblock": "🚧",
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
            scope = _clip(params.get("path", ""))
            where = f" in {scope}" if scope and scope != "." else ""
            detail = (
                f"Searching codebase{where} ({query!r})"
                if query
                else f"Searching codebase{where}"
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
        case "run_tests":
            detail = "Running tests"
        case "read_scratchpad":
            detail = "Reading the scratchpad"
        case "update_scratchpad":
            section = _clip(params.get("section", ""))
            detail = f"Updating the scratchpad ({section})"
        case "report_roadblock":
            detail = f"Reporting a {_clip(params.get('kind', ''))} roadblock"
        case _:
            detail = f"Running {tool_name}"
    return f"{emoji} {detail}"


class WriteRestrictedError(PermissionError):
    pass


@dataclass(frozen=True)
class ToolRuntime:
    root: Path
    driver: LanguageDriver
    policy: AccessPolicy | None = None
    # Read-only worktree that supplies installed dependencies a fresh
    # recovery worktree does not have yet.
    dependency_root: Path | None = None

    def resolve(self, filepath: str) -> Path:
        path = resolve_in_root(self.root, filepath)
        if self.dependency_root is None or path.exists():
            return path
        if not is_dependency_path(self.rel(path)):
            return path
        shared = resolve_in_root(self.dependency_root, filepath)
        return shared if shared.exists() else path

    def base_of(self, path: Path) -> Path:
        """The root a resolved path lives under."""
        if self.dependency_root is not None and not path.is_relative_to(
            self.root
        ):
            return self.dependency_root
        return self.root

    def writable(self, filepath: str) -> Path:
        """Resolve a write target the trusted policy allows, without aliases."""
        rel = self.rel(resolve_in_root(self.root, filepath))
        if self.policy is None or not self.policy.can_write(rel):
            role = self.policy.role if self.policy else "this agent"
            raise WriteRestrictedError(f"{role} may not modify {rel}")
        return resolve_in_root(self.root, filepath, write=True)

    def rel(self, path: Path) -> str:
        return path.relative_to(self.base_of(path)).as_posix()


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
    shared = configurable.get(DEPENDENCY_ROOT_KEY)
    dependency_root = Path(shared).resolve(strict=True) if shared else None
    return ToolRuntime(root, driver, policy, dependency_root)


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


def _commit_source(rt: ToolRuntime, path: Path, source: str) -> str:
    rel = rt.rel(path)
    rt.driver.check_syntax(source, rel)
    formatted = rt.driver.format(source, rel, rt.root)
    rt.driver.check_syntax(formatted, rel)
    _atomic_write(path, formatted)
    return formatted


def _echo(rel: str, source: str) -> str:
    """The file after an edit, so the agent need not read it again."""
    if len(source) > MAX_ECHO_CHARS:
        return f"\n\n[{rel} is too large to echo; read only what you need]"
    return f"\n\nCurrent {rel}:\n```\n{source}```"


# ------------------------------------------------------------------- tools


@tool
def read_file(
    filepath: str,
    config: RunnableConfig,
    start_line: int | None = None,
    end_line: int | None = None,
) -> str:
    """Read the raw content of a file inside the task worktree.

    The path is relative to the worktree root. Optional 1-based inclusive
    `start_line` and `end_line` return only that slice with line numbers.
    """
    _, content = _read(runtime_from_config(config), filepath)
    if start_line is None and end_line is None:
        return content
    lines = content.splitlines()
    lo = max(1, start_line or 1)
    hi = min(len(lines), end_line if end_line is not None else len(lines))
    if lo > hi:
        return ""
    return "\n".join(f"{num}: {lines[num - 1]}" for num in range(lo, hi + 1))


@tool
def search_codebase(query: str, config: RunnableConfig, path: str = ".") -> str:
    """Search the task worktree with ripgrep (regex).

    Returns `path:line:text` matches. `path` narrows the search to a file or
    directory inside the worktree. Searching an installed dependency (for
    example `.venv/lib/python3.14/site-packages/textual`) also descends into
    hidden and git-ignored files, so a third-party API can be found without
    reading its modules one at a time.
    """
    rt = runtime_from_config(config)
    rg = shutil.which("rg")
    if rg is None:
        raise RuntimeError("ripgrep (`rg`) is not installed in the sandbox")
    target = rt.resolve(path)
    if not target.exists():
        raise FileNotFoundError(f"{path} does not exist")
    rel = rt.rel(target)
    argv = [
        rg,
        "--line-number",
        "--no-heading",
        "--color=never",
        "--max-count=20",
        "--max-columns=240",
        # Explicit globs still win over `--no-ignore`, so runtime state and
        # credentials stay invisible even inside a dependency tree.
        "--glob=!.git",
        "--glob=!.faberflow",
        "--glob=!.env",
        "--glob=!.env.*",
    ]
    if is_dependency_path(rel):
        argv += ["--hidden", "--no-ignore"]
    argv += ["-e", query, rel]
    proc = run_bounded(
        argv,
        rt.base_of(target),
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
    updated = _commit_source(
        rt,
        path,
        rt.driver.replace_node(
            source, target_identifier, new_code, parent_class
        ),
    )
    scope = f"{parent_class}." if parent_class else ""
    rel = rt.rel(path)
    return f"Replaced {scope}{target_identifier} in {rel}" + _echo(rel, updated)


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
    updated = _commit_source(
        rt,
        path,
        rt.driver.insert_node(source, target_class, new_code, position),
    )
    where = target_class or "module"
    rel = rt.rel(path)
    return f"Inserted code into {where} of {rel} ({position})" + _echo(
        rel, updated
    )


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
    updated = _commit_source(
        rt,
        path,
        rt.driver.upsert_module_statement(
            source, statement_type, variable_name, statement_code
        ),
    )
    rel = rt.rel(path)
    return f"Upserted {statement_type} {variable_name} in {rel}" + _echo(
        rel, updated
    )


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
    rel = rt.rel(path)
    return f"Added import to {rel}" + _echo(
        rel, _commit_source(rt, path, updated)
    )


@tool
def write_whole_file(
    filepath: str, content: str, config: RunnableConfig
) -> str:
    """Create a file, or rewrite one you may modify, with `content`.

    Source files are syntax-checked and formatted. For a small change to a
    large file, the AST tools are cheaper.
    """
    rt = runtime_from_config(config)
    path = rt.writable(filepath)
    rel = rt.rel(path)
    if rt.driver.handles(rel):
        rt.driver.check_syntax(content, rel)
        content = rt.driver.format(content, rel, rt.root)
        rt.driver.check_syntax(content, rel)
    _atomic_write(path, content)
    return f"Wrote {rel} ({len(content.splitlines())} lines)"


def _scratchpad(config: RunnableConfig) -> Scratchpad:
    path = (config or {}).get("configurable", {}).get(SCRATCHPAD_KEY)
    if not path:
        raise PathSecurityError("this agent has no scratchpad")
    return Scratchpad(Path(path))


@tool
def run_tests(config: RunnableConfig, files: list[str] | None = None) -> str:
    """Run the task's tests and return the outcome with the filtered output.

    Without `files` every test file of the task runs. Pass a subset of the
    task's test files to focus on one of them.
    """
    runner: Callable[[list[str] | None], str] | None = (
        (config or {}).get("configurable", {}).get(RUN_TESTS_KEY)
    )
    if runner is None:
        raise PathSecurityError("this agent cannot run tests")
    return runner(files)


@tool
def read_scratchpad(config: RunnableConfig) -> str:
    """Read your scratchpad: progress, decisions and roadblocks so far."""
    return _scratchpad(config).render()


@tool
def update_scratchpad(
    section: str,
    content: str,
    config: RunnableConfig,
    mode: str = "append",
) -> str:
    """Record progress, a decision or a blocker in your scratchpad.

    `section` is `progress`, `decisions` or `roadblocks`; `mode` is `append`
    or `replace`. Sections are size-limited: keep only what a fresh run would
    need to continue (batch status, what passed, what is left, why you chose
    an approach).
    """
    if mode not in ("append", "replace"):
        raise ValueError("mode must be 'append' or 'replace'")
    return _scratchpad(config).update(section, content, append=mode == "append")


@tool
def report_roadblock(
    kind: str, details: str, config: RunnableConfig, attempts: str = ""
) -> str:
    """Stop and report a blocker you cannot fix inside the files you own.

    `kind` is `environment` (a file you may not edit is broken, for example a
    shared test fixture, or a dependency is missing) or `plan` (the approved
    plan or an interface contract cannot be built as written). Do not work
    around a blocker. After calling this, end your turn with a short summary.
    """
    if kind not in ("environment", "plan"):
        raise ValueError("kind must be 'environment' or 'plan'")
    _scratchpad(config).record_roadblock(
        Roadblock(kind=kind, details=details.strip(), attempts=attempts.strip())
    )
    return (
        "Roadblock recorded. Stop now: end your turn with a one-paragraph "
        "summary of what is blocked and what you tried."
    )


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
        run_tests,
        read_scratchpad,
        update_scratchpad,
        report_roadblock,
    )
}


class Role(StrEnum):
    ARCHITECT = "architect"
    TEST_PLANNER = "test_planner"
    BUILDER = "builder"
    RECONCILIATION = "reconciliation"
    TECH_WRITER = "tech_writer"
    TASK_REVIEW = "task_review"


_READERS = ("read_file", "search_codebase", "inspect_ast_exports")
# Tools bound to one task's graph state (its tests and its scratchpad).
_TASK_TOOLS = frozenset(
    {"run_tests", "read_scratchpad", "update_scratchpad", "report_roadblock"}
)

TOOL_ACCESS: dict[Role, frozenset[str]] = {
    Role.ARCHITECT: frozenset(_READERS),
    Role.TEST_PLANNER: frozenset(_READERS),
    Role.BUILDER: frozenset(ALL_TOOLS),
    # Reconciliation fixes merged code outside any single task.
    Role.RECONCILIATION: frozenset(ALL_TOOLS) - _TASK_TOOLS,
    Role.TECH_WRITER: frozenset({"read_file", "write_whole_file"}),
    Role.TASK_REVIEW: frozenset(_READERS),
}


def tools_for(role: Role) -> list[BaseTool]:
    allowed = TOOL_ACCESS[role]
    return [t for name, t in ALL_TOOLS.items() if name in allowed]
