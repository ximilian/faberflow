"""Replay journal for agent runs, stored in each worktree's private git dir.

LangGraph re-runs a node whose checkpoint was not written (crash, kill). Agent
edits survive in the worktree, so a recorded run is not repeated: its summary
is returned instead. The journal disappears with the worktree.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from faberflow import git

JOURNAL_NAME = "faberflow-ops.json"


def _journal(worktree: Path) -> Path:
    git_dir = git.run_git(worktree, "rev-parse", "--absolute-git-dir").strip()
    return Path(git_dir) / JOURNAL_NAME


def _load(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def completed(worktree: Path, operation: str) -> dict[str, Any] | None:
    return _load(_journal(worktree)).get(operation)


def record(worktree: Path, operation: str, result: dict[str, Any]) -> None:
    path = _journal(worktree)
    entries = _load(path)
    entries[operation] = result
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(entries, handle)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def run_once[T](
    worktree: Path,
    operation: str,
    invoke: Callable[[], T],
    summarize: Callable[[T], dict[str, Any]],
) -> tuple[T | None, dict[str, Any]]:
    """Run `invoke` unless `operation` already completed in this worktree.

    Returns (result, summary); result is None when replayed from the journal.
    """
    done = completed(worktree, operation)
    if done is not None:
        return None, done
    result = invoke()
    summary = summarize(result)
    record(worktree, operation, summary)
    return result, summary
