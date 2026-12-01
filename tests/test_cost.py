from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from faberflow.audit import AuditLog
from faberflow.cli import app
from faberflow.cost import (
    agent_of,
    format_value,
    load_records,
    phase_of,
    render_rich,
    roadmap_report,
    session_report,
    to_csv,
    to_json,
)
from faberflow.paths import ProjectPaths
from faberflow.roadmap import (
    ROADMAP_TEMPLATE,
    FeatureProgress,
    FeatureStatus,
    parse_roadmap,
)
from faberflow.scaffold import GITIGNORE_ENTRIES
from faberflow.session import reset_session, session_reset_plan

runner = CliRunner()

TURN = {
    "input_tokens": 1000,
    "output_tokens": 100,
    "cached_tokens": 400,
    "cost": 0.02,
    "cost_details": {"upstream_inference_cost": 0.0196},
}


def _rec(
    *,
    task: str | None = None,
    source: str = "tdd_build",
    cost: float = 0.0,
    ts: str = "2026-12-01T10:00:00+00:00",
    model: str | None = "m1",
    session: str = "s1",
    invocation: str = "i1",
    operation: str | None = None,
    kind: str = "call",
    inp: int = 0,
    cached: int = 0,
) -> dict[str, Any]:
    return {
        "kind": kind,
        "ts": ts,
        "invocation": invocation,
        "session_id": session,
        "task_id": task,
        "operation": operation,
        "source": source,
        "model": model,
        "input_tokens": inp,
        "output_tokens": 0,
        "cached_tokens": cached,
        "cache_creation_tokens": 0,
        "reasoning_tokens": 0,
        "cost_usd": cost,
        "upstream_cost_usd": None,
        "premium_requests": 0.0,
        "status_code": None,
    }


def test_billed_calls_reach_the_ledger_and_nothing_else(tmp_path: Path) -> None:
    ledger = tmp_path / "cost" / "ledger.jsonl"
    log = AuditLog(tmp_path / "logs" / "feat-a", ledger=ledger)
    log.master(
        "llm_turn",
        usage=TURN,
        source="software_architect",
        operation="feat-a:software_architect:0",
        model="anthropic/claude-opus-5.5",
    )
    log.task(
        "t1",
        "llm_turn",
        usage=TURN,
        source="tdd_build",
        operation="feat-a:t1:tdd_build:0",
        model="anthropic/claude-sonnet-5.5",
    )
    log.master(
        "structured_output",
        usage=TURN,
        source="structured_call",
        operation="feat-a:business_analyst:0",
    )
    log.task(
        "t1",
        "operation_failed",
        source="tdd_build",
        operation="feat-a:t1:tdd_build:1",
        status_code=402,
    )
    log.master("tool_call", name="read_file")
    log.task("t1", "llm_turn", usage={"input_tokens": 0, "cost": 0.0})

    records = load_records(ledger)
    assert [r["kind"] for r in records] == [
        "call",
        "call",
        "call",
        "call_failed",
    ]
    first, second, structured, failed = records
    assert first["session_id"] == "feat-a"
    assert first["task_id"] is None
    assert first["cost_usd"] == pytest.approx(0.02)
    assert first["upstream_cost_usd"] == pytest.approx(0.0196)
    assert first["cached_tokens"] == 400
    assert first["model"] == "anthropic/claude-opus-5.5"
    assert second["task_id"] == "t1"
    assert agent_of(structured) == "business_analyst"
    assert phase_of(structured) == "planning"
    assert failed["status_code"] == 402
    assert failed["cost_usd"] == 0


def test_phase_mapping() -> None:
    assert phase_of({"source": "tdd_build"}) == "build"
    assert phase_of({"source": "review_task"}) == "review"
    assert phase_of({"source": "technical_writer"}) == "docs"
    assert phase_of({"source": "mystery"}) == "other"
    wrapped = {"source": "structured_call", "operation": "f:test_planner:2"}
    assert agent_of(wrapped) == "test_planner"
    assert phase_of(wrapped) == "planning"


def test_session_rows_add_up_to_the_total() -> None:
    records = [
        _rec(source="software_architect", cost=1.0, ts="2026-12-01T08:00:00"),
        _rec(task="a", cost=2.0, ts="2026-12-01T09:00:00"),
        _rec(
            task="a", source="review_task", cost=0.5, ts="2026-12-01T09:30:00"
        ),
        _rec(
            task="b", cost=1.5, ts="2026-12-01T10:00:00", inp=1000, cached=400
        ),
        _rec(kind="call_failed", task="b", ts="2026-12-01T10:05:00"),
    ]
    report = session_report(records, "Session s1", cumulative=True)
    section = report.sections[0]
    assert [r["label"] for r in section.rows] == ["(not in a task)", "a", "b"]
    assert sum(r["cost_usd"] for r in section.rows) == pytest.approx(5.0)
    assert section.total["cost_usd"] == pytest.approx(5.0)
    assert section.rows[-1]["running_usd"] == pytest.approx(5.0)
    a = section.rows[1]
    assert a["build_usd"] == pytest.approx(2.0)
    assert a["review_usd"] == pytest.approx(0.5)
    assert a["other_usd"] == pytest.approx(0.0)
    assert section.total["calls"] == 4
    assert section.total["failed"] == 1
    assert any("40.0%" in note for note in report.notes)
    assert any("Failed operations: 1" in note for note in report.notes)


@pytest.mark.parametrize(
    ("by", "labels"),
    [
        ("agent", ["software_architect", "tdd_build", "review_task"]),
        ("phase", ["planning", "build", "review"]),
        ("model", ["m1", "m2"]),
        ("invocation", ["i1", "i2"]),
    ],
)
def test_group_views(by: str, labels: list[str]) -> None:
    records = [
        _rec(
            source="software_architect", cost=1.0, model="m1", invocation="i1"
        ),
        _rec(
            task="a",
            cost=2.0,
            model="m2",
            invocation="i2",
            ts="2026-12-01T11:00:00",
        ),
        _rec(
            task="a",
            source="review_task",
            cost=0.5,
            model="m1",
            invocation="i2",
            ts="2026-12-01T11:30:00",
        ),
    ]
    section = session_report(records, "S", by=by).sections[0]
    assert sorted(r["label"] for r in section.rows) == sorted(labels)
    assert sum(r["cost_usd"] for r in section.rows) == pytest.approx(3.5)


def test_roadmap_report_projection_and_removed_sessions() -> None:
    roadmap = parse_roadmap(ROADMAP_TEMPLATE)
    first, second = roadmap.features
    merged = FeatureProgress(
        first, roadmap.session_id(first), FeatureStatus.MERGED, ""
    )
    running = FeatureProgress(
        second, roadmap.session_id(second), FeatureStatus.IN_PROGRESS, ""
    )
    records = [
        _rec(session=merged.session_id, task="t", cost=3.0),
        _rec(session=running.session_id, cost=1.0),
        _rec(session="lorem-ipsum-old", cost=0.5),
    ]
    known = {merged.session_id, running.session_id}
    report = roadmap_report(
        "lorem-ipsum", "Milestone", [merged, running], records, known
    )
    features = report.sections[0]
    assert [r["label"] for r in features.rows] == [
        "first-feature",
        "second-feature",
    ]
    assert [r["running_usd"] for r in features.rows] == [
        pytest.approx(3.0),
        pytest.approx(4.0),
    ]
    assert features.total["cost_usd"] == pytest.approx(4.0)
    notes = " ".join(report.notes)
    assert "1 features left" in notes
    assert "no longer in state: $0.50" in notes


def test_exports_and_rendering() -> None:
    records = [_rec(task="a", cost=0.25, ts="2026-12-01T09:00:00")]
    report = session_report(records, "Session s1")
    data = json.loads(to_json([report]))
    row = data[0]["sections"][0]["rows"][0]
    assert row["cost_usd"] == pytest.approx(0.25)
    assert "upstream_cost_usd" in row
    header = to_csv([report]).splitlines()[1]
    assert "upstream_cost_usd" in header.split(",")
    assert len(render_rich(report)) >= 2

    assert format_value(0, "usd") == "-"
    assert format_value(0.0042, "usd") == "$0.0042"
    assert format_value(2.5, "usd") == "$2.50"
    assert format_value(1500, "tokens") == "1.5k"
    assert format_value(2_000_000, "tokens") == "2.0M"


def test_ledger_survives_session_reset(project: ProjectPaths) -> None:
    log = AuditLog(project.session_logs("feat-a"), ledger=project.cost_ledger)
    log.task("t1", "llm_turn", usage=TURN, source="tdd_build")
    plan = session_reset_plan(project, None, "feat-a", "faberflow", "main")
    reset_session(project, None, plan)
    assert not project.session_logs("feat-a").exists()
    assert [r["session_id"] for r in load_records(project.cost_ledger)] == [
        "feat-a"
    ]


def test_cost_directory_is_gitignored() -> None:
    assert ".faberflow/cost/" in GITIGNORE_ENTRIES


def test_cost_command(
    project: ProjectPaths, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(project.root)
    log = AuditLog(project.session_logs("feat-a"), ledger=project.cost_ledger)
    log.task("t1", "llm_turn", usage=TURN, source="tdd_build", model="m")

    result = runner.invoke(app, ["cost", "-s", "feat-a", "--format", "json"])
    assert result.exit_code == 0, result.output
    total = json.loads(result.output)[0]["sections"][0]["total"]
    assert total["cost_usd"] == pytest.approx(0.02)

    result = runner.invoke(app, ["cost", "--all"])
    assert result.exit_code == 0, result.output
    assert "Total" in result.output

    result = runner.invoke(app, ["cost", "-s", "nothing-here"])
    assert result.exit_code == 0, result.output
    assert "No billed calls" in result.output

    target = tmp_path / "cost.csv"
    result = runner.invoke(
        app, ["cost", "--all", "--format", "csv", "-o", str(target)]
    )
    assert result.exit_code == 0, result.output
    assert "upstream_cost_usd" in target.read_text(encoding="utf-8")

    for args in (
        ["cost", "--all", "--by", "nope"],
        ["cost", "--all", "-o", str(target)],
        ["cost", "--all", "--session", "feat-a"],
        ["cost", "--file", "x.yaml"],
    ):
        assert runner.invoke(app, args).exit_code != 0, args
