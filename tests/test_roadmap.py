from __future__ import annotations

import copy
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml
from langgraph.checkpoint.sqlite import SqliteSaver
from typer.testing import CliRunner

from faberflow.cli import app
from faberflow.config import load_config
from faberflow.graph import (
    GATE_INTEGRATION,
    GATE_TASK_APPROVAL,
    Runtime,
    build_graphs,
)
from faberflow.paths import ProjectPaths, validate_identifier
from faberflow.persistence import open_checkpointer
from faberflow.roadmap import (
    _EXAMPLE,
    ROADMAP_TEMPLATE,
    FeatureStatus,
    RoadmapError,
    feature_counts,
    feature_objective,
    feature_progress,
    idle_reason,
    load_roadmap,
    milestone_now,
    next_feature,
    parse_roadmap,
    pending_actions,
    roadmap_schema,
)
from faberflow.session import (
    apply_gate_decision,
    continue_master,
    is_roadmap_session,
    master_snapshot,
    roadmap_progress,
    start_master,
)
from faberflow.state import HumanDecision, MasterPhase, MasterState
from tests.conftest import FakeSuite, git

cli = CliRunner()


def _example() -> dict[str, Any]:
    return copy.deepcopy(_EXAMPLE)


def _parse(data: dict[str, Any]):
    return parse_roadmap(yaml.safe_dump(data))


def _feature(feature_id: str, *deps: str) -> dict[str, Any]:
    return {
        "feature_id": feature_id,
        "title": feature_id.title(),
        "objective": f"Build {feature_id}",
        "acceptance_criteria": [f"{feature_id} works"],
        "depends_on": list(deps),
    }


def test_the_published_example_is_valid() -> None:
    roadmap = _parse(_example())
    assert [f.feature_id for f in roadmap.features] == [
        "invoice-model",
        "invoice-export",
    ]
    assert roadmap.features[1].depends_on == ["invoice-model"]
    for feature in roadmap.features:
        validate_identifier(roadmap.session_id(feature), "session id")


def test_schema_is_strict_documented_and_carries_an_example() -> None:
    schema = roadmap_schema()
    assert schema["additionalProperties"] is False
    assert schema["examples"] == [_EXAMPLE]
    assert schema["properties"]["schema_version"]["const"] == 1
    feature = schema["$defs"]["Feature"]
    assert feature["additionalProperties"] is False
    for definition in (schema, feature):
        undocumented = [
            name
            for name, prop in definition["properties"].items()
            if name != "schema_version" and "description" not in prop
        ]
        assert not undocumented
    assert set(feature["required"]) == {
        "feature_id",
        "title",
        "objective",
        "acceptance_criteria",
    }
    json.dumps(schema)  # serialisable for the CLI


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (
            lambda d: d["features"].append(_feature("invoice-model")),
            "duplicate",
        ),
        (
            lambda d: d["features"][0].update(depends_on=["invoice-export"]),
            "not listed before it",
        ),
        (
            lambda d: d["features"][0].update(depends_on=["invoice-model"]),
            "depends on itself",
        ),
        (
            lambda d: d["features"][0].update(depends_on=["ghost"]),
            "'ghost'",
        ),
        (lambda d: d.update(features=[]), "features"),
        (lambda d: d.update(schema_version=2), "schema_version"),
        (lambda d: d.update(unexpected="x"), "unexpected"),
        (lambda d: d["features"][0].update(acceptance_criteria=[]), "criteria"),
        (lambda d: d["features"][0].update(feature_id="bad id"), "feature_id"),
        (lambda d: d["features"][0].update(feature_id="x" * 33), "feature_id"),
        (lambda d: d.update(milestone_id="m" * 32), "milestone_id"),
        (lambda d: d.pop("goal"), "goal"),
        (lambda d: d["features"][0].pop("objective"), "objective"),
        (lambda d: d["features"][0].update(title=""), "title"),
        (lambda d: d["features"][0].update(depends_on="x"), "depends_on"),
        (lambda d: d.update(features={"a": 1}), "features"),
    ],
    ids=[
        "duplicate",
        "forward-dependency",
        "self-dependency",
        "unknown-dependency",
        "no-features",
        "future-version",
        "unknown-field",
        "no-criteria",
        "bad-slug",
        "long-feature-id",
        "long-milestone-id",
        "missing-goal",
        "missing-objective",
        "empty-title",
        "depends-on-not-a-list",
        "features-not-a-list",
    ],
)
def test_invalid_roadmaps_are_rejected_with_the_offending_field(
    mutate, message: str
) -> None:
    data = _example()
    mutate(data)
    with pytest.raises(RoadmapError, match=message):
        _parse(data)


def test_unreadable_roadmaps_are_roadmap_errors(tmp_path: Path) -> None:
    with pytest.raises(RoadmapError, match="cannot read"):
        load_roadmap(tmp_path / "missing.yaml")
    with pytest.raises(RoadmapError, match="not valid YAML"):
        parse_roadmap("features: [unclosed")
    with pytest.raises(RoadmapError, match="<root>"):
        parse_roadmap("- just\n- a list\n")
    with pytest.raises(RoadmapError, match="<root>"):
        parse_roadmap("")


def test_session_ids_of_the_longest_names_are_still_valid() -> None:
    data = _example()
    data["milestone_id"] = "m" * 31
    data["features"][0]["feature_id"] = "f" * 32
    data["features"][1]["depends_on"] = ["f" * 32]
    roadmap = _parse(data)
    validate_identifier(roadmap.session_id(roadmap.features[0]), "session id")


def test_feature_objective_carries_the_context_a_planner_needs() -> None:
    roadmap = _parse(_example())
    text = feature_objective(roadmap, roadmap.features[1])
    assert "Invoicing" in text and "Invoice export" in text
    assert "- The CSV has one row per line item" in text
    assert "Invoice data model" in text  # what it builds on
    assert "Notes: Reuse the Invoice model" in text
    first = feature_objective(roadmap, roadmap.features[0])
    assert "Builds on" not in first and "Notes" not in first


def _state(phase: MasterPhase, **fields: Any) -> MasterState:
    return MasterState(session_id="s", objective="o", phase=phase, **fields)


def _progress(states: dict[str, MasterState], merged: set[str]):
    data = _example()
    data["features"].append(_feature("invoice-list", "invoice-export"))
    data["features"].append(_feature("invoice-audit"))
    roadmap = _parse(data)
    return feature_progress(
        roadmap,
        lambda sid: states.get(sid),
        lambda commit: commit in merged,
    )


def _statuses(progress) -> list[FeatureStatus]:
    return [p.status for p in progress]


def test_progress_walks_from_not_started_to_merged() -> None:
    nothing = _progress({}, set())
    assert _statuses(nothing) == [
        FeatureStatus.NOT_STARTED,
        FeatureStatus.WAITING,
        FeatureStatus.WAITING,
        FeatureStatus.NOT_STARTED,
    ]
    assert nothing[1].detail == "needs invoice-model merged"
    chosen = next_feature(nothing)
    assert chosen is not None and chosen.feature.feature_id == "invoice-model"

    running = _progress(
        {"billing-v1-invoice-model": _state(MasterPhase.EXECUTING)}, set()
    )
    assert running[0].status is FeatureStatus.IN_PROGRESS
    chosen = next_feature(running)  # finish what is running first
    assert chosen is not None and chosen.session_id.endswith("invoice-model")

    done = _state(
        MasterPhase.COMPLETED,
        approved_commit="abc",
        integration_branch="faberflow/s/integration",
    )
    waiting = _progress({"billing-v1-invoice-model": done}, set())
    assert waiting[0].status is FeatureStatus.AWAITING_MERGE
    assert waiting[1].status is FeatureStatus.WAITING
    chosen = next_feature(waiting)  # independent work may proceed
    assert chosen is not None and chosen.feature.feature_id == "invoice-audit"
    (action,) = pending_actions(waiting, "main")
    assert "faberflow/s/integration" in action and "main" in action

    merged = _progress({"billing-v1-invoice-model": done}, {"abc"})
    assert merged[0].status is FeatureStatus.MERGED
    assert merged[1].status is FeatureStatus.NOT_STARTED
    assert pending_actions(merged, "main") == []


def test_aborted_features_block_their_dependants_and_ask_for_a_reset() -> None:
    aborted = _state(MasterPhase.ABORTED, error="plan rejected")
    progress = _progress({"billing-v1-invoice-model": aborted}, set())
    assert progress[0].status is FeatureStatus.ABORTED
    assert progress[1].status is FeatureStatus.WAITING
    reason = idle_reason(progress[:2], "main")
    assert "faberflow reset -s billing-v1-invoice-model" in reason
    assert "rename" in reason


def test_milestone_complete_message() -> None:
    done = {
        f"billing-v1-{f}": _state(MasterPhase.COMPLETED, approved_commit="abc")
        for f in ("invoice-model", "invoice-export")
    }
    progress = _progress(done, {"abc"})[:2]
    assert next_feature(progress) is None
    assert "complete" in idle_reason(progress, "main")


def test_milestone_counts_and_now_summarise_the_actionable_status() -> None:
    nothing = _progress({}, set())
    assert feature_counts(nothing) == (0, 4)
    assert milestone_now(nothing) is FeatureStatus.NOT_STARTED

    # A running feature is what `roadmap run` continues, even with others
    # awaiting their merge.
    running = _progress(
        {
            "billing-v1-invoice-model": _state(MasterPhase.EXECUTING),
            "billing-v1-invoice-audit": _state(
                MasterPhase.COMPLETED, approved_commit="abc"
            ),
        },
        set(),
    )
    assert milestone_now(running) is FeatureStatus.IN_PROGRESS

    blocked = _progress(
        {
            "billing-v1-invoice-model": _state(
                MasterPhase.COMPLETED, approved_commit="abc"
            ),
            "billing-v1-invoice-audit": _state(
                MasterPhase.ABORTED, error="plan rejected"
            ),
        },
        set(),
    )
    # Nothing can run, so the human action (the merge) outranks the abort.
    assert milestone_now(blocked) is FeatureStatus.AWAITING_MERGE

    done = {
        f"billing-v1-{f}": _state(MasterPhase.COMPLETED, approved_commit="abc")
        for f in (
            "invoice-model",
            "invoice-export",
            "invoice-list",
            "invoice-audit",
        )
    }
    merged = _progress(done, {"abc"})
    assert feature_counts(merged) == (4, 4)
    assert milestone_now(merged) is FeatureStatus.MERGED


def _milestone(milestone_id: str, *features: str) -> dict[str, Any]:
    return {
        "milestone_id": milestone_id,
        "title": f"{milestone_id} title",
        "goal": f"{milestone_id} goal",
        "features": [_feature(name) for name in features],
    }


def _write_roadmaps(project: ProjectPaths, *files: tuple[str, str]) -> None:
    for name, milestone_id in files:
        (project.dir / name).write_text(
            yaml.safe_dump(
                _milestone(
                    milestone_id, f"{milestone_id}-one", f"{milestone_id}-two"
                )
            ),
            encoding="utf-8",
        )


def test_roadmap_files_are_discovered_in_file_name_order(
    project: ProjectPaths,
) -> None:
    assert project.roadmap_files == []
    _write_roadmaps(project, ("roadmap.yaml", "first"))
    assert project.roadmap_files == [project.roadmap_file]
    _write_roadmaps(project, ("roadmap-billing.yaml", "billing"))
    (project.dir / "notes.yaml").write_text("not a roadmap")
    assert [p.name for p in project.roadmap_files] == [
        "roadmap-billing.yaml",
        "roadmap.yaml",
    ]


def test_cli_status_summarises_every_milestone(
    project: ProjectPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(project.root)
    _write_roadmaps(project, ("roadmap.yaml", "core"))
    _write_roadmaps(project, ("roadmap-billing.yaml", "billing"))

    result = cli.invoke(app, ["roadmap", "status"])
    assert result.exit_code == 0, result.output
    assert "Roadmaps" in result.output
    for milestone_id in ("core", "billing"):
        assert milestone_id in result.output
        assert "0/2" in result.output  # nothing merged yet
    assert result.output.index("billing") < result.output.index("core")
    # The non-default milestone must be run explicitly, or it never starts.
    assert (
        "Next: faberflow roadmap run .faberflow/roadmap-billing.yaml (billing-one)"
        in result.output
    )
    assert "Next: faberflow roadmap run (core-one)" in result.output
    # A summary does not list features.
    assert "billing-two" not in result.output


def test_cli_status_details_lists_every_feature(
    project: ProjectPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(project.root)
    _write_roadmaps(project, ("roadmap.yaml", "core"))
    _write_roadmaps(project, ("roadmap-billing.yaml", "billing"))

    result = cli.invoke(app, ["roadmap", "status", "--details"])
    assert result.exit_code == 0, result.output
    assert "Roadmaps" in result.output
    for milestone_id in ("core", "billing"):
        assert (
            f"Milestone {milestone_id} · {milestone_id} title" in result.output
        )
        assert f"{milestone_id}-one" in result.output
        assert f"{milestone_id}-two" in result.output


def test_cli_status_keeps_an_explicit_file_per_feature(
    project: ProjectPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(project.root)
    _write_roadmaps(project, ("roadmap.yaml", "core"))
    _write_roadmaps(project, ("roadmap-billing.yaml", "billing"))

    result = cli.invoke(
        app,
        ["roadmap", "status", ".faberflow/roadmap-billing.yaml", "--details"],
    )
    assert result.exit_code == 0, result.output
    assert "Milestone billing · billing title" in result.output
    assert "billing-one" in result.output
    assert "Roadmaps" not in result.output
    assert "core-one" not in result.output


def test_cli_status_skips_a_broken_roadmap_with_a_warning(
    project: ProjectPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(project.root)
    _write_roadmaps(project, ("roadmap.yaml", "core"))
    (project.dir / "roadmap-broken.yaml").write_text("features: [unclosed")

    result = cli.invoke(app, ["roadmap", "status"])
    assert result.exit_code == 0, result.output
    assert "warning" in result.output and "roadmap-broken.yaml" in result.output
    assert "not valid YAML" in result.output
    assert "core" in result.output


def test_cli_status_fails_when_no_roadmap_loads(
    project: ProjectPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(project.root)
    empty = cli.invoke(app, ["roadmap", "status"])
    assert empty.exit_code == 1, empty.output
    assert "no roadmap found" in empty.output

    (project.dir / "roadmap-broken.yaml").write_text("features: [unclosed")
    broken = cli.invoke(app, ["roadmap", "status"])
    assert broken.exit_code == 1, broken.output
    assert "not valid YAML" in broken.output


def test_cli_status_refuses_two_roadmaps_with_the_same_milestone_id(
    project: ProjectPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(project.root)
    _write_roadmaps(project, ("roadmap.yaml", "core"))
    _write_roadmaps(project, ("roadmap-copy.yaml", "core"))

    result = cli.invoke(app, ["roadmap", "status"])
    assert result.exit_code == 0, result.output
    assert "already defined in" in result.output
    assert (
        "roadmap.yaml" in result.output and "roadmap-copy.yaml" in result.output
    )
    # The duplicate is skipped, so only one milestone gets a header and a hint.
    assert result.output.count("Roadmaps") == 1
    assert result.output.count("Next:") == 1


def test_sessions_of_any_roadmap_file_are_roadmap_sessions(
    project: ProjectPaths,
) -> None:
    _write_roadmaps(project, ("roadmap-billing.yaml", "billing"))
    assert is_roadmap_session(project, "billing-billing-one")
    assert not is_roadmap_session(project, "unrelated")


@pytest.fixture
def saver(project: ProjectPaths) -> Iterator[SqliteSaver]:
    with open_checkpointer(project.state_db) as s:
        yield s


@pytest.fixture
def runtime(project: ProjectPaths, fake_suite: FakeSuite) -> Runtime:
    return Runtime(
        project,
        load_config(project),
        fake_suite,  # type: ignore[arg-type]
    )


def _run_to_completion(graphs, session: str) -> MasterState:
    assert tuple(master_snapshot(graphs, session).next) == (GATE_TASK_APPROVAL,)
    apply_gate_decision(
        graphs, session, "task_approval", HumanDecision(action="approve")
    )
    continue_master(graphs, session)
    assert tuple(master_snapshot(graphs, session).next) == (GATE_INTEGRATION,)
    apply_gate_decision(
        graphs, session, "integration_decision", HumanDecision(action="approve")
    )
    continue_master(graphs, session)
    return MasterState.model_validate(master_snapshot(graphs, session).values)


def test_features_advance_only_after_a_human_merges_into_the_base_branch(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    roadmap = _parse(
        {
            "milestone_id": "ms",
            "title": "Calc",
            "goal": "Operations",
            "features": [
                _feature("add-op"),
                _feature("mul-op", "add-op"),
            ],
        }
    )

    def statuses() -> list[FeatureStatus]:
        return _statuses(roadmap_progress(runtime, graphs, roadmap))

    assert statuses() == [FeatureStatus.NOT_STARTED, FeatureStatus.WAITING]
    first = next_feature(roadmap_progress(runtime, graphs, roadmap))
    assert first is not None
    fake_suite.ops = ("add",)
    start_master(
        graphs, first.session_id, feature_objective(roadmap, first.feature)
    )
    assert statuses()[0] is FeatureStatus.IN_PROGRESS
    state = _run_to_completion(graphs, first.session_id)
    assert state.phase is MasterPhase.COMPLETED
    assert "Build add-op" in state.objective

    # Completed but unmerged work is not visible to dependants.
    progress = roadmap_progress(runtime, graphs, roadmap)
    assert [p.status for p in progress] == [
        FeatureStatus.AWAITING_MERGE,
        FeatureStatus.WAITING,
    ]
    assert next_feature(progress) is None
    assert state.integration_branch in pending_actions(progress, "main")[0]

    root = runtime.paths.root
    git(
        root,
        "merge",
        "--no-ff",
        "-q",
        "-m",
        "merge add-op",
        state.integration_branch,
    )
    assert statuses() == [FeatureStatus.MERGED, FeatureStatus.NOT_STARTED]
    second = next_feature(roadmap_progress(runtime, graphs, roadmap))
    assert second is not None and second.feature.feature_id == "mul-op"

    fake_suite.ops = ("mul",)
    start_master(
        graphs, second.session_id, feature_objective(roadmap, second.feature)
    )
    planned = MasterState.model_validate(
        master_snapshot(graphs, second.session_id).values
    )
    assert planned.planning_base == git(root, "rev-parse", "main").strip()
    assert "Builds on features already merged: Add-Op" in planned.objective


def test_cli_schema_prints_the_json_schema(tmp_path: Path) -> None:
    result = cli.invoke(app, ["roadmap", "schema"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == roadmap_schema()
    target = tmp_path / "roadmap.schema.json"
    assert (
        cli.invoke(app, ["roadmap", "schema", "-o", str(target)]).exit_code == 0
    )
    assert json.loads(target.read_text()) == roadmap_schema()


@pytest.mark.parametrize("command", ["check", "status", "run"])
@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("features: [unclosed", "not valid YAML"),
        ("", "invalid roadmap"),
        ("milestone_id: only-this\n", "invalid roadmap"),
    ],
    ids=["bad-yaml", "empty", "missing-fields"],
)
def test_cli_rejects_a_wrong_roadmap_file(
    project: ProjectPaths,
    monkeypatch: pytest.MonkeyPatch,
    command: str,
    content: str,
    message: str,
) -> None:
    monkeypatch.chdir(project.root)
    project.roadmap_file.write_text(content)
    result = cli.invoke(app, ["roadmap", command])
    assert result.exit_code == 1, result.output
    assert message in result.output


@pytest.mark.parametrize("command", ["check", "status", "run"])
def test_cli_reports_a_missing_roadmap_file(
    project: ProjectPaths, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    monkeypatch.chdir(project.root)
    result = cli.invoke(app, ["roadmap", command, "nope.yaml"])
    assert result.exit_code == 1, result.output
    assert "cannot read" in result.output


def test_cli_init_writes_a_valid_template(
    project: ProjectPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(project.root)
    assert parse_roadmap(ROADMAP_TEMPLATE).features
    result = cli.invoke(app, ["roadmap", "init"])
    assert result.exit_code == 0, result.output
    assert project.roadmap_file.read_text() == ROADMAP_TEMPLATE
    assert cli.invoke(app, ["roadmap", "check"]).exit_code == 0

    project.roadmap_file.write_text("keep me")
    again = cli.invoke(app, ["roadmap", "init"])
    assert again.exit_code == 1 and "--force" in again.output
    assert project.roadmap_file.read_text() == "keep me"
    assert cli.invoke(app, ["roadmap", "init", "--force"]).exit_code == 0


def test_cli_init_hints_when_the_file_is_not_discovered(
    project: ProjectPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(project.root)
    named = project.dir / "plan.yaml"
    result = cli.invoke(app, ["roadmap", "init", str(named)])
    assert result.exit_code == 0, result.output
    assert named.read_text() == ROADMAP_TEMPLATE
    assert "roadmap*.yaml" in result.output

    quiet = cli.invoke(
        app, ["roadmap", "init", str(project.dir / "roadmap-x.yaml")]
    )
    assert quiet.exit_code == 0, quiet.output
    assert "roadmap*.yaml" not in quiet.output


def test_cli_check_validates_the_default_file(
    project: ProjectPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(project.root)
    missing = cli.invoke(app, ["roadmap", "check"])
    assert missing.exit_code == 1 and "cannot read" in missing.output

    project.roadmap_file.write_text(yaml.safe_dump(_example()))
    ok = cli.invoke(app, ["roadmap", "check"])
    assert ok.exit_code == 0, ok.output
    assert "billing-v1: 2 features" in ok.output
    assert "invoice-export  (after: invoice-model)" in ok.output

    bad = _example()
    bad["features"][0]["depends_on"] = ["ghost"]
    other = project.root / "bad.yaml"
    other.write_text(yaml.safe_dump(bad))
    result = cli.invoke(app, ["roadmap", "check", str(other)])
    assert result.exit_code == 1 and "'ghost'" in result.output


def test_cli_roadmap_run_resume_unblocks_the_active_feature(
    project: ProjectPaths,
    fake_suite: FakeSuite,
    runner_faults,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.test_cli_workshop import _NoEngines, _scripted_questionary

    monkeypatch.chdir(project.root)
    monkeypatch.setattr("faberflow.providers.EngineRegistry", _NoEngines)
    monkeypatch.setattr(
        "faberflow.agents.LLMAgentSuite", lambda *a, **k: fake_suite
    )
    fake_suite.ops = ("add",)
    project.roadmap_file.write_text(
        yaml.safe_dump(
            {
                "milestone_id": "ms",
                "title": "Calc",
                "goal": "Operations",
                "features": [_feature("add-op")],
            }
        )
    )

    no_active = cli.invoke(app, ["roadmap", "run", "--resume"])
    assert no_active.exit_code == 0, no_active.output
    assert "No feature is in progress." in no_active.output
    assert project.read_current_session() is None

    _scripted_questionary(monkeypatch, {"Approve the task plan?": None})
    gate_paused = cli.invoke(app, ["roadmap", "run"])
    assert gate_paused.exit_code == 0, gate_paused.output
    assert "Re-run faberflow roadmap run to continue." in gate_paused.output

    fake_suite.run_tests = False
    runner_faults.infra_on = {1}
    fake_suite.build_failures["t-add"] = 10
    _scripted_questionary(monkeypatch, {"Approve the task plan?": "approve"})
    paused = cli.invoke(app, ["roadmap", "run"])
    assert paused.exit_code == 1, paused.output
    assert "Tests cannot run" in paused.output
    assert "faberflow roadmap run --resume" in paused.output

    _scripted_questionary(
        monkeypatch,
        {
            "Select a blocked task:": lambda choices: choices[0].value,
            "Action for t-add": "resume",
        },
    )
    task_blocked = cli.invoke(app, ["roadmap", "run", "--resume"])
    assert task_blocked.exit_code == 0, task_blocked.output
    assert (
        "Use faberflow roadmap run --resume to unblock them"
        in task_blocked.output
    )
    doc = cli.invoke(app, ["doctor", "-o", "-"])
    assert doc.exit_code == 0, doc.output
    assert "faberflow roadmap run --resume" in doc.output

    fake_suite.build_failures["t-add"] = 0
    _scripted_questionary(
        monkeypatch,
        {
            "Select a blocked task:": lambda choices: choices[0].value,
            "Action for t-add": "retry",
            "Approve integration?": "approve",
        },
    )
    resumed = cli.invoke(app, ["roadmap", "run", "--resume"])
    assert resumed.exit_code == 0, resumed.output
    assert "Session ms-add-op finished" in resumed.output
    assert "Merge" in resumed.output
