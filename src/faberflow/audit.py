"""JSONL audit logs: `master.jsonl` and one `{agent_name}_{task_id}.jsonl`."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from faberflow.paths import validate_identifier
from faberflow.state import utcnow

_locks: dict[Path, threading.Lock] = {}
_locks_guard = threading.Lock()


def _lock_for(path: Path) -> threading.Lock:
    with _locks_guard:
        return _locks.setdefault(path, threading.Lock())


class AuditLog:
    def __init__(self, session_dir: Path) -> None:
        self.session_dir = session_dir

    @property
    def master_path(self) -> Path:
        return self.session_dir / "master.jsonl"

    def task_path(self, agent_name: str, task_id: str) -> Path:
        validate_identifier(agent_name, "agent name")
        return (
            self.session_dir
            / f"{agent_name}_{validate_identifier(task_id, 'task id')}.jsonl"
        )

    def master(self, event: str, **fields: Any) -> None:
        self._append(self.master_path, event, fields)

    def task(
        self, agent_name: str, task_id: str, event: str, **fields: Any
    ) -> None:
        self._append(
            self.task_path(agent_name, task_id),
            event,
            {"task_id": task_id, **fields},
        )

    def _append(self, path: Path, event: str, fields: dict[str, Any]) -> None:
        record = {"ts": utcnow(), "event": event, **fields}
        line = json.dumps(record, default=str, ensure_ascii=False)
        with _lock_for(path):
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
