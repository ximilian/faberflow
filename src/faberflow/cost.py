"""Cost ledger views behind `faberflow cost`.

The ledger (`.faberflow/cost/ledger.jsonl`) holds one line per billed LLM call,
written by `AuditLog` as calls happen and kept across `reset`. Older spend that
only exists in `.faberflow/logs/` is not counted: the ledger starts with the
first call made after it was introduced.

Every view aggregates the same records, so the rows of a section add up to its
total. `cost_usd` is the provider's billed figure; `upstream_cost_usd` is the
provider's own breakdown, exported unchanged and never used to derive a figure.
"""

from __future__ import annotations

import csv
import io
import json
import statistics
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from faberflow.roadmap import FeatureProgress, FeatureStatus

BUILD = "build"
REVIEW = "review"
OTHER = "other"
NOT_IN_TASK = "(not in a task)"
UNKNOWN = "unknown"
STRUCTURED_SOURCE = "structured_call"
BY_CHOICES = ("task", "phase", "agent", "model", "invocation")
FORMATS = ("table", "json", "csv")

# Agents that run outside a task; `structured_call` is a shared wrapper, so its
# agent is read from the operation id instead (`<thread>:<agent>:<n>`).
PHASE_BY_AGENT: dict[str, str] = {
    "business_analyst": "planning",
    "software_architect": "planning",
    "test_planner": "planning",
    "tdd_build": BUILD,
    "review_task": REVIEW,
    "technical_writer": "docs",
}


def load_records(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if isinstance(record, dict) and record.get("kind") in {
            "call",
            "call_failed",
        }:
            records.append(record)
    return records


def agent_of(record: Mapping[str, Any]) -> str:
    source = str(record.get("source") or UNKNOWN)
    if source == STRUCTURED_SOURCE:
        parts = str(record.get("operation") or "").split(":")
        if len(parts) >= 2 and parts[-2]:
            return parts[-2]
    return source


def phase_of(record: Mapping[str, Any]) -> str:
    return PHASE_BY_AGENT.get(agent_of(record), OTHER)


@dataclass
class Bucket:
    calls: int = 0
    failed: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0
    cache_creation_tokens: int = 0
    cost_usd: float = 0.0
    upstream_cost_usd: float = 0.0
    premium_requests: float = 0.0
    first_ts: str = ""
    phases: dict[str, float] = field(default_factory=dict)

    def add(self, record: Mapping[str, Any]) -> None:
        ts = str(record.get("ts") or "")
        if ts and (not self.first_ts or ts < self.first_ts):
            self.first_ts = ts
        if record.get("kind") == "call_failed":
            self.failed += 1
            return
        self.calls += 1
        self.input_tokens += int(record.get("input_tokens") or 0)
        self.output_tokens += int(record.get("output_tokens") or 0)
        self.cached_tokens += int(record.get("cached_tokens") or 0)
        self.reasoning_tokens += int(record.get("reasoning_tokens") or 0)
        self.cache_creation_tokens += int(
            record.get("cache_creation_tokens") or 0
        )
        self.premium_requests += float(record.get("premium_requests") or 0)
        cost = float(record.get("cost_usd") or 0.0)
        self.cost_usd += cost
        upstream = record.get("upstream_cost_usd")
        if upstream is not None:
            self.upstream_cost_usd += float(upstream)
        phase = phase_of(record)
        self.phases[phase] = self.phases.get(phase, 0.0) + cost


def _bucket(records: Iterable[Mapping[str, Any]]) -> Bucket:
    bucket = Bucket()
    for record in records:
        bucket.add(record)
    return bucket


def _group(
    records: Iterable[Mapping[str, Any]],
    key: Callable[[Mapping[str, Any]], str],
) -> dict[str, Bucket]:
    groups: dict[str, Bucket] = {}
    for record in records:
        groups.setdefault(key(record), Bucket()).add(record)
    return groups


def _fields(bucket: Bucket) -> dict[str, Any]:
    build = bucket.phases.get(BUILD, 0.0)
    review = bucket.phases.get(REVIEW, 0.0)
    return {
        "cost_usd": round(bucket.cost_usd, 6),
        "build_usd": round(build, 6),
        "review_usd": round(review, 6),
        "other_usd": round(bucket.cost_usd - build - review, 6),
        "calls": bucket.calls,
        "failed": bucket.failed,
        "input_tokens": bucket.input_tokens,
        "output_tokens": bucket.output_tokens,
        "cached_tokens": bucket.cached_tokens,
        "reasoning_tokens": bucket.reasoning_tokens,
        "cache_creation_tokens": bucket.cache_creation_tokens,
        "upstream_cost_usd": round(bucket.upstream_cost_usd, 6),
        "premium_requests": bucket.premium_requests,
    }


@dataclass(frozen=True)
class Column:
    key: str
    label: str
    kind: str = "text"
    shown: bool = True


@dataclass
class Section:
    title: str
    columns: list[Column]
    rows: list[dict[str, Any]]
    total: dict[str, Any]


@dataclass
class Report:
    title: str
    sections: list[Section]
    notes: list[str] = field(default_factory=list)


_COST_COLUMNS = [
    Column("cost_usd", "Cost", "usd"),
    Column("calls", "Calls", "int"),
    Column("input_tokens", "In / out", "pair"),
    Column("output_tokens", "Out", "tokens", shown=False),
    Column("cached_tokens", "Cached", "tokens", shown=False),
    Column("failed", "Failed", "int"),
    Column("upstream_cost_usd", "Upstream", "usd", shown=False),
    Column("reasoning_tokens", "Reasoning", "tokens", shown=False),
    Column("cache_creation_tokens", "Cache write", "tokens", shown=False),
    Column("premium_requests", "Premium req", "text", shown=False),
]
_PHASE_COLUMNS = [
    Column("build_usd", "Build", "usd"),
    Column("review_usd", "Review", "usd"),
    Column("other_usd", "Other", "usd"),
]
_RUNNING = Column("running_usd", "Running", "usd")

_GROUP_KEYS: dict[str, Callable[[Mapping[str, Any]], str]] = {
    "task": lambda r: str(r.get("task_id") or NOT_IN_TASK),
    "phase": phase_of,
    "agent": agent_of,
    "model": lambda r: str(r.get("model") or UNKNOWN),
    "invocation": lambda r: str(r.get("invocation") or UNKNOWN),
}
_GROUP_LABELS = {
    "task": "Task",
    "phase": "Phase",
    "agent": "Agent",
    "model": "Model",
    "invocation": "Run",
}


def _section(
    title: str,
    by: str,
    records: Sequence[Mapping[str, Any]],
    *,
    cumulative: bool = False,
) -> Section:
    groups = _group(records, _GROUP_KEYS[by])
    order = sorted(groups, key=lambda k: (groups[k].first_ts, k))
    phase_columns = _PHASE_COLUMNS if by == "task" else []
    columns = [
        Column("label", _GROUP_LABELS[by]),
        *_COST_COLUMNS[:1],
        *phase_columns,
        *_COST_COLUMNS[1:],
    ]
    if cumulative:
        columns.append(_RUNNING)
    rows: list[dict[str, Any]] = []
    running = 0.0
    for key in order:
        row = {"label": key, **_fields(groups[key])}
        running += row["cost_usd"]
        row["running_usd"] = running
        rows.append(row)
    total = {"label": "Total", **_fields(_bucket(records))}
    return Section(title, columns, rows, total)


def _insights(records: Sequence[Mapping[str, Any]]) -> list[str]:
    bucket = _bucket(records)
    notes: list[str] = []
    if bucket.input_tokens:
        rate = bucket.cached_tokens / bucket.input_tokens
        notes.append(
            f"Cache hit rate: {rate:.1%} of input tokens were cached reads"
        )
    if bucket.failed:
        notes.append(
            f"Failed operations: {bucket.failed} (no usage reported, cost "
            "unknown, not included in the totals)"
        )
    if bucket.premium_requests:
        notes.append(
            f"Premium requests (Copilot, not USD): {bucket.premium_requests:g}"
        )
    models = sorted({str(r["model"]) for r in records if r.get("model")})
    if models:
        notes.append("Models: " + ", ".join(models))
    return notes


def session_report(
    records: Sequence[Mapping[str, Any]],
    title: str,
    *,
    by: str = "task",
    cumulative: bool = False,
) -> Report:
    section = _section(
        f"By {_GROUP_LABELS[by].lower()}",
        by,
        records,
        cumulative=cumulative,
    )
    return Report(title, [section], _insights(records))


def roadmap_report(
    milestone_id: str,
    title: str,
    progress: Sequence[FeatureProgress],
    records: Sequence[Mapping[str, Any]],
    known_sessions: set[str],
) -> Report:
    own = {p.session_id for p in progress}
    scoped = [r for r in records if r.get("session_id") in own]
    groups = _group(scoped, lambda r: str(r.get("session_id")))
    visible = {"label", "status", "cost_usd", "calls", "failed", "running_usd"}
    columns = [
        Column("label", "Feature"),
        Column("status", "Status"),
        *_COST_COLUMNS[:1],
        *_PHASE_COLUMNS,
        *_COST_COLUMNS[1:],
        _RUNNING,
    ]
    columns = [replace(c, shown=c.key in visible) for c in columns]
    rows: list[dict[str, Any]] = []
    running = 0.0
    for item in progress:
        bucket = groups.get(item.session_id, Bucket())
        running += bucket.cost_usd
        rows.append(
            {
                "label": item.feature.feature_id,
                "status": item.status.value,
                **_fields(bucket),
                "running_usd": running,
            }
        )
    total = {"label": "Total", **_fields(_bucket(scoped))}
    features = Section("By feature", columns, rows, total)
    sections = [
        features,
        _section("By phase", "phase", scoped),
        _section("By model", "model", scoped),
    ]
    removed = [
        r
        for r in records
        if str(r.get("session_id", "")).startswith(f"{milestone_id}-")
        and r.get("session_id") not in known_sessions
    ]
    report = Report(title, sections, _projection(progress, groups))
    if removed:
        spent = _bucket(removed)
        report.notes.append(
            f"Sessions of this milestone no longer in state: "
            f"${spent.cost_usd:.2f} across {spent.calls} calls "
            "(kept in the ledger, not in any feature row)"
        )
    report.notes.extend(_insights(scoped))
    return report


def _projection(
    progress: Sequence[FeatureProgress], groups: Mapping[str, Bucket]
) -> list[str]:
    merged = [
        groups[p.session_id].cost_usd
        for p in progress
        if p.status is FeatureStatus.MERGED and p.session_id in groups
    ]
    remaining = sum(
        p.status not in (FeatureStatus.MERGED, FeatureStatus.ABORTED)
        for p in progress
    )
    if not remaining:
        return ["Projection: no features left"]
    if not merged:
        return ["Projection: no merged feature has ledger spend to use yet"]
    mean = statistics.fmean(merged)
    return [
        f"Projection (rough): {remaining} features left × ${mean:.2f} mean "
        f"of {len(merged)} merged = about ${remaining * mean:.2f} more "
        f"(merged features range ${min(merged):.2f}–${max(merged):.2f})"
    ]


def _money(value: float) -> str:
    if value == 0:
        return "-"
    if abs(value) >= 0.1:
        return f"${value:.2f}"
    return f"${value:.4f}"


def _tokens(value: int) -> str:
    if value == 0:
        return "-"
    if value >= 1_000_000:
        return f"{value / 1_000_000:.1f}M"
    if value >= 1_000:
        return f"{value / 1_000:.1f}k"
    return str(value)


def format_value(value: Any, kind: str) -> str:
    if value is None:
        return "-"
    if kind == "usd":
        return _money(float(value))
    if kind == "tokens":
        return _tokens(int(value))
    return str(value)


def render_rich(report: Report) -> list[Any]:
    """Rich tables and note lines, in display order."""
    from rich.markup import escape
    from rich.table import Table

    out: list[Any] = []
    for section in report.sections:
        columns = [c for c in section.columns if c.shown]
        table = Table(title=f"{report.title} · {section.title}", padding=(0, 1))
        for column in columns:
            table.add_column(
                column.label,
                justify="left" if column.kind == "text" else "right",
            )
        for row in [*section.rows, section.total]:
            is_total = row is section.total
            cells = []
            for column in columns:
                if column.kind == "pair":
                    text = (
                        f"{_tokens(int(row.get(column.key) or 0))} / "
                        f"{_tokens(int(row.get('output_tokens') or 0))}"
                    )
                else:
                    text = format_value(row.get(column.key), column.kind)
                text = escape(text)
                cells.append(f"[bold]{text}[/]" if is_total else text)
            if is_total:
                table.add_section()
            table.add_row(*cells)
        out.append(table)
    out.extend(f"• {note}" for note in report.notes)
    return out


def to_json(reports: Sequence[Report]) -> str:
    return json.dumps([asdict(r) for r in reports], indent=2, default=str)


def to_csv(reports: Sequence[Report]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    for report in reports:
        for section in report.sections:
            writer.writerow([report.title, section.title])
            keys = [c.key for c in section.columns]
            writer.writerow(keys)
            for row in [*section.rows, section.total]:
                writer.writerow([row.get(key, "") for key in keys])
            writer.writerow([])
    return buffer.getvalue()


def known_session_ids(
    entries: Iterable[Sequence[FeatureProgress]],
) -> set[str]:
    return {p.session_id for progress in entries for p in progress}
