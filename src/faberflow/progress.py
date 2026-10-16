"""Live terminal activity display for master nodes and parallel task threads.

Each node, agent and tool emits its own `Activity` struct through the audit
stream; this module only tracks active lines and renders them with Rich.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from rich.console import Console, Group, RenderableType
from rich.live import Live
from rich.markup import escape
from rich.spinner import Spinner

from faberflow.audit import Activity, ActivitySink


def format_node(node: str) -> str:
    """Format a graph node name with Rich color markup."""
    return f"[bold cyan]{escape(node)}[/]"


def format_task(task_id: str) -> str:
    """Format a task identifier with Rich color markup."""
    return f"[bold magenta]{escape(task_id)}[/]"


def _coerce_activity(value: Any) -> Activity | None:
    if isinstance(value, Activity):
        return value
    if isinstance(value, str) and value:
        return Activity(detail=value)
    if isinstance(value, Mapping):
        return Activity(
            emoji=str(value.get("emoji") or ""),
            description=str(value.get("description") or ""),
            detail=str(value.get("detail") or ""),
        )
    return None


@dataclass
class _ActiveLine:
    node: str
    activity: Activity

    @classmethod
    def from_fields(
        cls, fields: dict[str, Any], default_node: str = ""
    ) -> _ActiveLine:
        node = str(fields.get("node") or default_node)
        act = _coerce_activity(fields.get("activity")) or Activity()
        return cls(
            node=node,
            activity=Activity(
                emoji=act.emoji or "⚙️",
                description=act.description or f"Running {node}",
                detail=act.detail,
            ),
        )

    def update(self, fields: dict[str, Any]) -> bool:
        incoming = _coerce_activity(fields.get("activity"))
        if incoming is None:
            return False
        merged = self.activity.merge(incoming)
        if merged == self.activity:
            return False
        self.activity = merged
        return True

    def format_markup(self, prefix: str = "") -> str:
        node = format_node(self.node)
        emoji = self.activity.emoji or "⚙️"
        desc = escape(self.activity.description or f"Running {self.node}")
        head = f"{prefix}{emoji} {node} [dim]—[/] {desc}"
        if self.activity.detail:
            return f"{head} [dim]·[/] {escape(self.activity.detail)}"
        return head


class ActivityTracker:
    """Thread-safe tracker of active master and parallel task operations."""

    def __init__(
        self,
        header: str,
        on_change: Callable[[], None] | None = None,
    ) -> None:
        self.header = header
        self._on_change = on_change
        self._lock = threading.Lock()
        self._master: _ActiveLine | None = None
        self._tasks: dict[str, _ActiveLine] = {}

    def handle_event(
        self, task_id: str | None, event: str, fields: dict[str, Any]
    ) -> None:
        changed = False
        with self._lock:
            if task_id is None:
                changed = self._handle_master(event, fields)
            else:
                changed = self._handle_task(task_id, event, fields)
        if changed and self._on_change is not None:
            self._on_change()

    def _handle_master(self, event: str, fields: dict[str, Any]) -> bool:
        match event:
            case "node_start":
                self._master = _ActiveLine.from_fields(fields)
                return True
            case "node_end" | "node_error":
                node = str(fields.get("node", ""))
                if self._master is not None and self._master.node == node:
                    self._master = None
                    return True
                return False
            case "task_dispatch":
                tid = str(fields.get("task_id", ""))
                if tid and tid not in self._tasks:
                    self._tasks[tid] = _ActiveLine.from_fields(
                        fields, default_node="starting"
                    )
                    return True
                return False
            case "task_settled" | "task_error":
                tid = str(fields.get("task_id", ""))
                return self._tasks.pop(tid, None) is not None
            case _:
                if self._master is not None:
                    return self._master.update(fields)
                return False

    def _handle_task(
        self, task_id: str, event: str, fields: dict[str, Any]
    ) -> bool:
        match event:
            case "node_start":
                self._tasks[task_id] = _ActiveLine.from_fields(fields)
                return True
            case "node_end" | "node_error":
                node = str(fields.get("node", ""))
                current = self._tasks.get(task_id)
                if (
                    current is not None
                    and current.node == node
                    and node == "finalize"
                ):
                    self._tasks.pop(task_id, None)
                    return True
                return False
            case _:
                current = self._tasks.get(task_id)
                if current is not None:
                    return current.update(fields)
                return False

    def lines(self) -> list[str]:
        """Return formatted Rich markup lines currently active."""
        with self._lock:
            result: list[str] = []
            if self._master is not None and not self._tasks:
                result.append(self._master.format_markup())
            for task_id in sorted(self._tasks):
                line = self._tasks[task_id]
                result.append(
                    line.format_markup(prefix=f"{format_task(task_id)} ")
                )
            return result

    def renderable(self) -> RenderableType:
        active = self.lines()
        if not active:
            return Spinner("dots", text=self.header)
        rows: list[RenderableType] = [
            Spinner("dots", text=self.header),
            *(Spinner("dots", text=f"  {row}") for row in active),
        ]
        return Group(*rows)


class LiveActivity:
    """Context manager that binds a Runtime's event sink to a Rich Live view."""

    def __init__(
        self,
        console: Console,
        runtime: Any,
        header: str,
    ) -> None:
        self.console = console
        self.runtime = runtime
        self.tracker = ActivityTracker(header, on_change=self._refresh)
        self._live = Live(
            self.tracker.renderable(),
            console=console,
            transient=True,
            refresh_per_second=12.5,
        )
        self._prev_sink: ActivitySink | None = None

    def _refresh(self) -> None:
        self._live.update(self.tracker.renderable())

    def __enter__(self) -> LiveActivity:
        self._prev_sink = getattr(self.runtime, "on_event", None)
        self.runtime.on_event = self._on_event
        self._live.__enter__()
        return self

    def _on_event(
        self, task_id: str | None, event: str, fields: dict[str, Any]
    ) -> None:
        if self._prev_sink is not None:
            self._prev_sink(task_id, event, fields)
        self.tracker.handle_event(task_id, event, fields)

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        try:
            self._live.__exit__(exc_type, exc_val, exc_tb)
        finally:
            self.runtime.on_event = self._prev_sink
