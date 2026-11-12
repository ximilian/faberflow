"""Shell completion callbacks for session ids, task ids and help topics.

They run on every Tab press, so they import nothing heavy and read the log and
worktree directories instead of opening the checkpoint database. A callback
must never raise or print: a traceback would be pasted into the command line.
"""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Any

import typer

from faberflow.helptopics import TOPICS
from faberflow.paths import (
    InvalidIdentifierError,
    ProjectPaths,
    validate_identifier,
)

# Internal worktrees (_integration, _setup, _repair_*) are not tasks.
_INTERNAL_PREFIX = "_"
_TASK_LOG_PREFIX = "task_"

Completions = list[tuple[str, str]]


class Shell(StrEnum):
    """Shells Typer can generate a completion script for."""

    BASH = "bash"
    ZSH = "zsh"
    FISH = "fish"
    POWERSHELL = "powershell"
    PWSH = "pwsh"


def _is_valid(identifier: str) -> bool:
    try:
        validate_identifier(identifier)
    except InvalidIdentifierError:
        return False
    return True


def _subdirectory_names(folder: Path) -> set[str]:
    if not folder.is_dir():
        return set()
    return {p.name for p in folder.iterdir() if p.is_dir()}


def complete_session(incomplete: str) -> Completions:
    try:
        paths = ProjectPaths.discover()
        current = paths.read_current_session()
        names = _subdirectory_names(paths.logs_dir)
        names |= _subdirectory_names(paths.worktrees_dir)
        if current:
            names.add(current)
        return [
            (name, "current session" if name == current else "")
            for name in sorted(names)
            if name.startswith(incomplete) and _is_valid(name)
        ]
    except Exception:
        return []


def complete_task(ctx: typer.Context, incomplete: str) -> Completions:
    try:
        paths = ProjectPaths.discover()
        # `--session` only counts when it came before the task on the line.
        session = ctx.params.get("session") or paths.read_current_session()
        if not session:
            return []
        ids = {
            log.stem.removeprefix(_TASK_LOG_PREFIX)
            for log in paths.session_logs(session).glob(
                f"{_TASK_LOG_PREFIX}*.jsonl"
            )
        }
        ids |= {
            name
            for name in _subdirectory_names(paths.session_worktrees(session))
            if not name.startswith(_INTERNAL_PREFIX)
        }
        return [
            (task_id, "")
            for task_id in sorted(ids)
            if task_id.startswith(incomplete) and _is_valid(task_id)
        ]
    except Exception:
        return []


def complete_help_topic(ctx: typer.Context, incomplete: str) -> Completions:
    try:
        node: Any = ctx.find_root().command
        words = list(ctx.params.get("topic") or [])
        for word in words:
            node = getattr(node, "commands", {}).get(word)
            if node is None:
                return []
        names = list(getattr(node, "commands", {}))
        if not words:
            names = [*TOPICS, *names]
        return [
            (name, "")
            for name in dict.fromkeys(names)
            if name.startswith(incomplete)
        ]
    except Exception:
        return []
