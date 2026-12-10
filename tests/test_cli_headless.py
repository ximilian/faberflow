from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from faberflow import cli
from faberflow.cli import app
from faberflow.paths import ProjectPaths
from faberflow.session import master_config
from faberflow.state import ArchitecturePlan, TestPlan
from tests.test_cli_workshop import _cli_suite

runner = CliRunner()
SECRET = "sk-headless-secret-value-0123456789"


def _forbid_prompts(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_a: object, **_k: object) -> None:
        raise AssertionError("a headless run must never prompt")

    monkeypatch.setattr("questionary.select", refuse)
    monkeypatch.setattr("questionary.text", refuse)


@pytest.fixture
def headless(
    project: ProjectPaths, fake_suite, monkeypatch: pytest.MonkeyPatch
) -> ProjectPaths:
    _cli_suite(monkeypatch, project, fake_suite)
    _forbid_prompts(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    return project


def _start(*extra: str, sid: str = "hl") -> Any:
    return runner.invoke(
        app, ["run", "-s", sid, "-o", "Add", "--non-interactive", *extra]
    )


def _doc(result: Any) -> dict[str, Any]:
    document = json.loads(result.stdout)
    assert document["schema"] == 1
    assert SECRET not in result.output
    return document


def _decide(action: str, sid: str = "hl", *extra: str) -> Any:
    return runner.invoke(app, ["run", "-s", sid, "--decision", action, *extra])


def _checkpoint(project: ProjectPaths, sid: str) -> str:
    with cli._open(project, with_llm=False) as (_rt, graphs, _saver):
        snapshot = graphs.master.get_state(master_config(sid))
        return snapshot.config["configurable"]["checkpoint_id"]


def _decisions(project: ProjectPaths, sid: str) -> list[dict[str, Any]]:
    path = project.session_logs(sid) / "master.jsonl"
    events = [json.loads(line) for line in path.read_text().splitlines()]
    return [e for e in events if e.get("event") == "human_decision"]


def test_non_interactive_stops_at_plan_gate_with_json(
    headless: ProjectPaths,
) -> None:
    result = _start()
    assert result.exit_code == 10, result.output
    document = _doc(result)
    assert document["stop"] == "gate"
    assert document["active_node"] == "gate_human_task_approval"
    gate = document["gate"]
    assert gate["name"] == "task_approval" and gate["headless"] is True
    assert gate["allowed_actions"] == ["approve", "reject", "abort"]
    ArchitecturePlan.model_validate(gate["payload"]["plan"])
    for plan in gate["payload"]["test_plans"]:
        TestPlan.model_validate(plan)
    assert document["integration"] is None


def test_status_json_at_each_headless_gate(headless: ProjectPaths) -> None:
    assert _start().exit_code == 10
    result = runner.invoke(app, ["status", "-s", "hl", "--json"])
    assert result.exit_code == 0, result.output
    before = _doc(result)
    assert before["gate"]["name"] == "task_approval"

    assert _decide("approve").exit_code == 10
    result = runner.invoke(app, ["status", "--json"])
    after = _doc(result)
    assert after["gate"]["name"] == "integration"
    assert after["gate"]["allowed_actions"] == ["approve", "abort"]
    payload = after["gate"]["payload"]
    assert payload["verified_commit"] == after["integration"]["verified_commit"]
    assert payload["merged"] == ["t-add"] and payload["worktree"]
    assert [t["status"] for t in after["tasks"]] == ["completed"]
    assert after["usage"]["cost_usd"] >= 0


def test_status_json_is_read_only(headless: ProjectPaths) -> None:
    assert _start().exit_code == 10
    before = _checkpoint(headless, "hl")
    runner.invoke(app, ["status", "--json"])
    assert _checkpoint(headless, "hl") == before


def test_integration_approve_finishes(headless: ProjectPaths) -> None:
    _start()
    _decide("approve")
    verified = _doc(runner.invoke(app, ["status", "--json"]))["integration"][
        "verified_commit"
    ]
    result = _decide("approve")
    assert result.exit_code == 0, result.output
    document = _doc(result)
    assert document["stop"] == "finished" and document["phase"] == "completed"
    assert document["integration"]["verified_commit"] == verified


def test_abort_exits_13(headless: ProjectPaths) -> None:
    _start()
    result = _decide("abort")
    assert result.exit_code == 13, result.output
    assert _doc(result)["stop"] == "aborted"


def test_reject_reruns_architect_with_feedback(
    headless: ProjectPaths, fake_suite, tmp_path: Path
) -> None:
    _start()
    feedback = tmp_path / "feedback.md"
    feedback.write_text("split it in two\n")
    result = _decide("reject", "hl", "--feedback-file", str(feedback))
    assert result.exit_code == 10, result.output
    assert _doc(result)["gate"]["name"] == "task_approval"
    architect = [c for c in fake_suite.calls if c[0] == "software_architect"]
    assert [c[1] for c in architect][-1] == "split it in two"
    assert len(_decisions(headless, "hl")) == 1


def test_reject_needs_feedback_file(headless: ProjectPaths) -> None:
    _start()
    before = _checkpoint(headless, "hl")
    assert _decide("reject").exit_code == 2
    assert _checkpoint(headless, "hl") == before


def test_wrong_gate_or_action_leaves_state_untouched(
    headless: ProjectPaths,
) -> None:
    _start()
    before = _checkpoint(headless, "hl")
    assert _decide("approve", "hl", "--gate", "integration").exit_code == 2
    assert _decide("resume").exit_code == 2
    assert _decide("retry").exit_code == 2
    assert _decide("bogus").exit_code == 2
    assert _checkpoint(headless, "hl") == before


def test_decision_needs_a_headless_gate_and_a_session(
    headless: ProjectPaths,
) -> None:
    assert _decide("approve", "never-started").exit_code == 2
    _start()
    _decide("approve")
    _decide("approve")
    before = _checkpoint(headless, "hl")
    assert _decide("approve").exit_code == 2
    assert _checkpoint(headless, "hl") == before


def test_decision_replay_after_interruption(
    headless: ProjectPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    _start()
    import faberflow.session as session

    original = session.continue_master

    def die(*_a: object, **_k: object) -> None:
        raise RuntimeError("killed")

    monkeypatch.setattr(session, "continue_master", die)
    result = _decide("approve")
    assert result.exit_code == 1 and isinstance(result.exception, RuntimeError)
    monkeypatch.setattr(session, "continue_master", original)

    result = runner.invoke(app, ["run", "-s", "hl", "--non-interactive"])
    assert result.exit_code == 10, result.output
    assert _doc(result)["gate"]["name"] == "integration"
    plan_decisions = [
        e for e in _decisions(headless, "hl") if e["gate"].endswith("approval")
    ]
    assert len(plan_decisions) == 1
    again = runner.invoke(app, ["run", "-s", "hl", "--non-interactive"])
    assert again.exit_code == 10
    assert len(_decisions(headless, "hl")) == 1


def test_blocked_tasks_exit_11(headless: ProjectPaths, fake_suite) -> None:
    fake_suite.build_failures["t-add"] = 10
    _start()
    result = _decide("approve")
    assert result.exit_code == 11, result.output
    document = _doc(result)
    assert document["stop"] == "blocked"
    assert [t["status"] for t in document["tasks"]] == ["blocked"]


def test_environment_failure_exit_12(
    headless: ProjectPaths, fake_suite, runner_faults
) -> None:
    fake_suite.run_tests = False
    runner_faults.infra_on = {1}
    _start()
    result = _decide("approve")
    assert result.exit_code == 12, result.output
    assert _doc(result)["stop"] == "environment"


def test_objective_file(headless: ProjectPaths, tmp_path: Path) -> None:
    objective = tmp_path / "objective.md"
    objective.write_text("  Add operations\n", encoding="utf-8")
    args = ["run", "-s", "of", "--objective-file", str(objective)]
    result = runner.invoke(app, [*args, "--non-interactive"])
    assert result.exit_code == 10, result.output
    assert _doc(result)["objective"] == "Add operations"

    again = runner.invoke(app, args)
    assert again.exit_code == 1 and "already exists" in again.output


@pytest.mark.parametrize(
    ("content", "message"),
    [("  \n", "is empty"), ("x" * (64 * 1024 + 1), "larger than 64 KiB")],
)
def test_objective_file_rejects_bad_content(
    headless: ProjectPaths, tmp_path: Path, content: str, message: str
) -> None:
    objective = tmp_path / "objective.md"
    objective.write_text(content, encoding="utf-8")
    result = runner.invoke(
        app, ["run", "-s", "of", "--objective-file", str(objective)]
    )
    assert result.exit_code == 2
    assert message in result.output


def test_objective_file_conflicts_with_objective(
    headless: ProjectPaths, tmp_path: Path
) -> None:
    objective = tmp_path / "objective.md"
    objective.write_text("Add", encoding="utf-8")
    result = runner.invoke(
        app, ["run", "-o", "x", "--objective-file", str(objective)]
    )
    assert result.exit_code == 2 and "mutually exclusive" in result.output


def test_non_interactive_requires_session_and_objective(
    headless: ProjectPaths,
) -> None:
    result = runner.invoke(app, ["run", "--non-interactive"])
    assert result.exit_code == 1 and "no session given" in result.output
    result = runner.invoke(app, ["run", "-s", "new", "--non-interactive"])
    assert result.exit_code == 1 and "objective is required" in result.output
