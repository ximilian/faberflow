"""Durable journal of agent attempts, in each worktree's private git dir.

A node replayed after a crash reuses a completed attempt's result. An attempt
that started but never completed may have left edits in the worktree, so it is
not run again until a human authorizes a retry. This bounds repeats; it cannot
make external side effects (provider calls) exactly-once.
"""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from faberflow import git
from faberflow.audit import Activity, AuditHook
from faberflow.provider_errors import ProviderRequestError, http_failure

JOURNAL_NAME = "faberflow-ops.json"


class JournalError(RuntimeError):
    pass


class UncertainOperation(RuntimeError):
    def __init__(self, operation: str, attempt: int, cause: str) -> None:
        super().__init__(
            f"Agent operation {operation} (attempt {attempt}) did not "
            f"complete: {cause or 'interrupted'}. Any edits it made are still "
            "in the worktree: inspect them, then retry the agent or abort."
        )
        self.operation = operation
        self.attempt = attempt


class Entry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    state: Literal["started", "completed", "retry_authorized", "failed"]
    attempt: int = Field(ge=1)
    result: dict[str, Any] | None = None
    error: str = ""
    history: list[str] = Field(default_factory=list)


_ENTRIES = TypeAdapter(dict[str, Entry])


def journal_path(worktree: Path) -> Path:
    git_dir = git.run_git(worktree, "rev-parse", "--absolute-git-dir").strip()
    return Path(git_dir) / JOURNAL_NAME


def _load(path: Path) -> dict[str, Entry]:
    if not path.is_file():
        return {}
    try:
        return _ENTRIES.validate_json(path.read_bytes())
    except ValueError as exc:
        raise JournalError(
            f"operation journal {path} is unreadable; inspect it, or reset "
            f"the worktree to start over: {exc}"
        ) from exc


def _save(path: Path, entries: dict[str, Entry]) -> None:
    payload = json.dumps(
        {k: v.model_dump(mode="json") for k, v in entries.items()}
    )
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def _put(worktree: Path, operation: str, entry: Entry) -> None:
    path = journal_path(worktree)
    entries = _load(path)
    entries[operation] = entry
    _save(path, entries)


def completed(worktree: Path, operation: str) -> dict[str, Any] | None:
    entry = _load(journal_path(worktree)).get(operation)
    return entry.result if entry and entry.state == "completed" else None


def entry_of(worktree: Path, operation: str) -> Entry | None:
    return _load(journal_path(worktree)).get(operation)


def record(worktree: Path, operation: str, result: dict[str, Any]) -> None:
    _put(
        worktree, operation, Entry(state="completed", attempt=1, result=result)
    )


def list_prefix(worktree: Path, prefix: str) -> list[str]:
    """Return sorted operation ids in `worktree` starting with `prefix`."""
    return sorted(
        k for k in _load(journal_path(worktree)) if k.startswith(prefix)
    )


def delete_prefix(worktree: Path, prefix: str) -> list[str]:
    """Remove all journal entries whose operation id starts with `prefix`."""
    path = journal_path(worktree)
    entries = _load(path)
    removed = sorted(k for k in entries if k.startswith(prefix))
    if not removed:
        return []
    for key in removed:
        del entries[key]
    if entries:
        _save(path, entries)
    else:
        path.unlink(missing_ok=True)
    return removed


def authorize_retry(worktree: Path, operation: str, attempt: int) -> bool:
    """Allow one new attempt after `attempt` was left unfinished.

    Idempotent: a replayed or stale authorization changes nothing.
    """
    path = journal_path(worktree)
    entries = _load(path)
    entry = entries.get(operation)
    if entry is None or entry.state != "started" or entry.attempt != attempt:
        return False
    entries[operation] = entry.model_copy(update={"state": "retry_authorized"})
    _save(path, entries)
    return True


def run_once[T](
    worktree: Path,
    operation: str,
    invoke: Callable[[], T],
    summarize: Callable[[T], dict[str, Any]],
    *,
    read_only: bool = False,
    audit: AuditHook | None = None,
) -> tuple[T | None, dict[str, Any]]:
    """Run `invoke` unless `operation` already completed in this worktree.

    Returns (result, summary); result is None when replayed from the journal.
    Raises UncertainOperation instead of re-running an unfinished attempt,
    unless the agent is `read_only` (nothing to inspect).
    """
    emit = audit or (lambda _event, _fields: None)
    previous = _load(journal_path(worktree)).get(operation)
    if previous is not None and previous.state == "completed":
        assert previous.result is not None
        emit(
            "operation_reused",
            {
                "operation": operation,
                "attempt": previous.attempt,
                "result": previous.result,
                "activity": Activity(detail="♻️ Reusing completed operation"),
            },
        )
        return None, previous.result
    if previous is not None and previous.state == "started" and not read_only:
        emit(
            "operation_uncertain",
            {
                "operation": operation,
                "attempt": previous.attempt,
                "error": previous.error,
            },
        )
        raise UncertainOperation(operation, previous.attempt, previous.error)
    history = (
        [
            *previous.history,
            f"attempt {previous.attempt}: {previous.error or 'interrupted'}",
        ]
        if previous
        else []
    )
    started = Entry(
        state="started",
        attempt=previous.attempt + 1 if previous else 1,
        history=history,
    )
    _put(worktree, operation, started)
    emit(
        "operation_started",
        {"operation": operation, "attempt": started.attempt},
    )
    try:
        result = invoke()
        summary = summarize(result)
    except Exception as exc:
        cause = f"{type(exc).__name__}: {exc}"
        fields: dict[str, Any] = {
            "operation": operation,
            "attempt": started.attempt,
            "error": cause,
            "traceback": traceback.format_exc(),
        }
        failure = http_failure(exc)
        if failure is not None:
            status, body = failure
            fields["status_code"] = status
            fields["error_body"] = body
            if f"HTTP {status}" not in cause:
                # The gate shows only this string; the status is what tells a
                # rejected request from a timeout.
                cause += f" [HTTP {status}: {body}]"
                fields["error"] = cause
        emit("operation_failed", fields)
        # Rejected before any tool ran: nothing to inspect, so no uncertainty.
        pre_effect = isinstance(exc, ProviderRequestError) and not exc.effects
        state: Literal["started", "failed"] = (
            "failed" if pre_effect else "started"
        )
        with contextlib.suppress(OSError, JournalError):
            _put(
                worktree,
                operation,
                started.model_copy(update={"state": state, "error": cause}),
            )
        if read_only or pre_effect:
            raise
        raise UncertainOperation(operation, started.attempt, cause) from exc
    _put(
        worktree,
        operation,
        started.model_copy(update={"state": "completed", "result": summary}),
    )
    emit(
        "operation_completed",
        {"operation": operation, "attempt": started.attempt, "result": summary},
    )
    return result, summary
