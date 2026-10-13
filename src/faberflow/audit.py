"""JSONL debug trail: `master.jsonl` and one `task_{task_id}.jsonl`.

It exists to debug Faberflow itself, so records keep full prompts, tool
arguments and test output. Nothing is redacted: the logs are gitignored.
"""

from __future__ import annotations

import json
import threading
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from faberflow.paths import validate_identifier
from faberflow.state import utcnow

AuditHook = Callable[[str, dict[str, Any]], None]

# One per process, so records of a crashed run and of its resumption differ.
INVOCATION = uuid.uuid4().hex[:12]

_locks: dict[Path, threading.Lock] = {}
_locks_guard = threading.Lock()


def _encode(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    return str(value)


def _lock_for(path: Path) -> threading.Lock:
    with _locks_guard:
        return _locks.setdefault(path, threading.Lock())


class AuditLog:
    def __init__(self, session_dir: Path) -> None:
        self.session_dir = session_dir

    @property
    def master_path(self) -> Path:
        return self.session_dir / "master.jsonl"

    def task_path(self, task_id: str) -> Path:
        return (
            self.session_dir
            / f"task_{validate_identifier(task_id, 'task id')}.jsonl"
        )

    def master(self, event: str, **fields: Any) -> None:
        self._append(self.master_path, event, fields)

    def task(self, task_id: str, event: str, **fields: Any) -> None:
        self._append(
            self.task_path(task_id), event, {"task_id": task_id, **fields}
        )

    def _append(self, path: Path, event: str, fields: dict[str, Any]) -> None:
        record = {
            "ts": utcnow(),
            "invocation": INVOCATION,
            "event": event,
            **fields,
        }
        line = json.dumps(record, default=_encode, ensure_ascii=False)
        with _lock_for(path):
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
