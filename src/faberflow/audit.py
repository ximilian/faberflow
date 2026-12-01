"""JSONL debug trail: `master.jsonl` and one `task_{task_id}.jsonl`.

It exists to debug Faberflow itself, so records keep full prompts, tool
arguments and test output. Nothing is redacted: the logs are gitignored.
"""

from __future__ import annotations

import json
import threading
import uuid
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, is_dataclass, replace
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from faberflow.paths import validate_identifier
from faberflow.state import utcnow

AuditHook = Callable[[str, dict[str, Any]], None]
ActivitySink = Callable[[str | None, str, dict[str, Any]], None]

_USAGE_EVENTS = frozenset({"llm_turn", "llm_usage", "structured_output"})


def _int(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return 0
    return int(value)


def _float(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return 0.0
    return float(value)


def _format_tokens(count: int) -> str:
    if count >= 1_000_000:
        return f"{count / 1_000_000:.1f}M"
    if count >= 1_000:
        return f"{count / 1_000:.1f}k"
    return str(count)


def _format_usd(amount: float) -> str:
    if amount >= 0.1:
        return f"${amount:.2f}"
    return f"${amount:.4f}"


def _format_prem(requests: float) -> str:
    text = f"{requests:.2f}".rstrip("0").rstrip(".")
    return f"{text} prem req"


@dataclass(frozen=True)
class UsageTotals:
    """Normalized LLM token and cost totals across providers."""

    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0
    cost_usd: float = 0.0
    premium_requests: float = 0.0

    @property
    def empty(self) -> bool:
        return (
            self.calls == 0
            and self.input_tokens == 0
            and self.output_tokens == 0
            and self.cached_tokens == 0
            and self.reasoning_tokens == 0
            and self.cost_usd == 0.0
            and self.premium_requests == 0.0
        )

    def __add__(self, other: UsageTotals) -> UsageTotals:
        return UsageTotals(
            calls=self.calls + other.calls,
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cached_tokens=self.cached_tokens + other.cached_tokens,
            reasoning_tokens=self.reasoning_tokens + other.reasoning_tokens,
            cost_usd=self.cost_usd + other.cost_usd,
            premium_requests=self.premium_requests + other.premium_requests,
        )

    @classmethod
    def from_usage(cls, raw: Any) -> UsageTotals:
        if isinstance(raw, cls):
            return raw
        if not isinstance(raw, Mapping):
            return cls()
        in_details = raw.get("input_token_details")
        if not isinstance(in_details, Mapping):
            in_details = {}
        out_details = raw.get("output_token_details")
        if not isinstance(out_details, Mapping):
            out_details = {}
        inp = _int(raw.get("input_tokens") or raw.get("prompt_tokens"))
        out = _int(raw.get("output_tokens") or raw.get("completion_tokens"))
        cached = _int(
            raw.get("cached_tokens")
            or raw.get("cache_read_tokens")
            or in_details.get("cache_read")
        )
        reasoning = _int(
            raw.get("reasoning_tokens") or out_details.get("reasoning")
        )
        cost = _float(raw.get("cost_usd") or raw.get("cost"))
        prem = _float(raw.get("premium_requests"))
        calls = _int(raw.get("calls"))
        if calls == 0 and (inp or out or cached or reasoning or cost or prem):
            calls = 1
        return cls(
            calls=calls,
            input_tokens=inp,
            output_tokens=out,
            cached_tokens=cached,
            reasoning_tokens=reasoning,
            cost_usd=cost,
            premium_requests=prem,
        )

    def format_compact(self) -> str:
        """Compact summary with provider-native cost and token counts."""
        if self.empty:
            return ""
        parts: list[str] = []
        costs: list[str] = []
        if self.cost_usd > 0:
            costs.append(_format_usd(self.cost_usd))
        if self.premium_requests > 0:
            costs.append(_format_prem(self.premium_requests))
        if costs:
            parts.append(" + ".join(costs))
        if self.input_tokens or self.output_tokens or self.cached_tokens:
            inp = f"{_format_tokens(self.input_tokens)} in"
            if self.cached_tokens > 0:
                inp += f" ({_format_tokens(self.cached_tokens)} cached)"
            out = f"{_format_tokens(self.output_tokens)} out"
            parts.append(f"{inp} / {out}")
        elif self.calls > 0:
            noun = "call" if self.calls == 1 else "calls"
            parts.append(f"{self.calls} {noun}")
        return " · ".join(parts)


def file_usage(path: Path) -> UsageTotals:
    """Aggregate LLM usage recorded in a single JSONL audit log file."""
    if not path.is_file():
        return UsageTotals()
    totals = UsageTotals()
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return totals
    for line in lines:
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if (
            isinstance(record, Mapping)
            and record.get("event") in _USAGE_EVENTS
            and "usage" in record
        ):
            totals = totals + UsageTotals.from_usage(record["usage"])
    return totals


def task_usage(session_dir: Path, task_id: str) -> UsageTotals:
    """Aggregate LLM usage recorded for one task thread."""
    safe_id = validate_identifier(task_id, "task id")
    return file_usage(session_dir / f"task_{safe_id}.jsonl")


def session_usage(session_dir: Path) -> UsageTotals:
    """Aggregate LLM usage across master and all task logs in a session."""
    if not session_dir.is_dir():
        return UsageTotals()
    totals = file_usage(session_dir / "master.jsonl")
    for path in sorted(session_dir.glob("task_*.jsonl")):
        totals = totals + file_usage(path)
    return totals


@dataclass(frozen=True)
class Activity:
    """User-facing status of a node, agent or sub-step."""

    emoji: str = ""
    description: str = ""
    detail: str = ""

    def with_detail(self, detail: str) -> Activity:
        return replace(self, detail=detail)

    def merge(self, update: Activity) -> Activity:
        return Activity(
            emoji=update.emoji or self.emoji,
            description=update.description or self.description,
            detail=update.detail if update.detail else self.detail,
        )


# One per process, so records of a crashed run and of its resumption differ.
INVOCATION = uuid.uuid4().hex[:12]

_locks: dict[Path, threading.Lock] = {}
_locks_guard = threading.Lock()


def _encode(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    return str(value)


def _lock_for(path: Path) -> threading.Lock:
    with _locks_guard:
        return _locks.setdefault(path, threading.Lock())


class AuditLog:
    def __init__(
        self,
        session_dir: Path,
        on_event: ActivitySink | None = None,
        ledger: Path | None = None,
    ) -> None:
        self.session_dir = session_dir
        self._on_event = on_event
        self._ledger = ledger

    @property
    def master_path(self) -> Path:
        return self.session_dir / "master.jsonl"

    def task_path(self, task_id: str) -> Path:
        return (
            self.session_dir
            / f"task_{validate_identifier(task_id, 'task id')}.jsonl"
        )

    def master(self, event: str, **fields: Any) -> None:
        self._append(self.master_path, None, event, fields)

    def task(self, task_id: str, event: str, **fields: Any) -> None:
        self._append(
            self.task_path(task_id),
            task_id,
            event,
            {"task_id": task_id, **fields},
        )

    def _append(
        self,
        path: Path,
        task_id: str | None,
        event: str,
        fields: dict[str, Any],
    ) -> None:
        record = {
            "ts": utcnow(),
            "invocation": INVOCATION,
            "event": event,
            **fields,
        }
        _write_line(path, record)
        if self._ledger is not None:
            entry = ledger_record(self.session_dir.name, task_id, event, record)
            if entry is not None:
                _write_line(self._ledger, entry)
        if self._on_event is not None:
            self._on_event(task_id, event, fields)


def _write_line(path: Path, record: dict[str, Any]) -> None:
    line = json.dumps(record, default=_encode, ensure_ascii=False)
    with _lock_for(path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")


LEDGER_CALL_EVENTS = frozenset({"llm_turn", "llm_usage", "structured_output"})
LEDGER_FAILED_EVENTS = frozenset({"operation_failed"})


def ledger_record(
    session_id: str,
    task_id: str | None,
    event: str,
    record: Mapping[str, Any],
) -> dict[str, Any] | None:
    """The cost-ledger line for one audit record, or None if it costs nothing.

    Only billed calls are kept: a failed operation has no usage, so it is
    recorded as a count with its cost unknown. `upstream_cost_usd` is the
    provider's own figure and is kept beside the billed `cost_usd` unchanged.
    """
    raw = record.get("usage")
    details: Mapping[str, Any] = {}
    cache_creation = 0
    if event in LEDGER_FAILED_EVENTS:
        kind = "call_failed"
        totals = UsageTotals()
    elif event in LEDGER_CALL_EVENTS and raw is not None:
        kind = "call"
        totals = UsageTotals.from_usage(raw)
        if totals.empty:
            return None
        if isinstance(raw, Mapping):
            found = raw.get("cost_details")
            details = found if isinstance(found, Mapping) else {}
            in_details = raw.get("input_token_details")
            if isinstance(in_details, Mapping):
                cache_creation = _int(in_details.get("cache_creation"))
    else:
        return None
    upstream = details.get("upstream_inference_cost")
    model = record.get("model")
    return {
        "kind": kind,
        "ts": record.get("ts"),
        "invocation": record.get("invocation"),
        "session_id": session_id,
        "task_id": task_id,
        "operation": record.get("operation"),
        "source": record.get("source"),
        "model": model if isinstance(model, str) and model else None,
        "input_tokens": totals.input_tokens,
        "output_tokens": totals.output_tokens,
        "cached_tokens": totals.cached_tokens,
        "cache_creation_tokens": cache_creation,
        "reasoning_tokens": totals.reasoning_tokens,
        "cost_usd": totals.cost_usd,
        "upstream_cost_usd": (
            _float(upstream) if isinstance(upstream, int | float) else None
        ),
        "premium_requests": totals.premium_requests,
        "status_code": record.get("status_code"),
    }
