from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from langgraph.checkpoint.sqlite import SqliteSaver

from faberflow.config import load_config
from faberflow.graph import (
    GATE_BLOCKED_TASKS,
    GATE_INTEGRATION,
    GATE_TASK_APPROVAL,
    Runtime,
    build_graphs,
)
from faberflow.paths import ProjectPaths
from faberflow.persistence import list_thread_ids, open_checkpointer
from faberflow.session import (
    SessionError,
    apply_gate_decision,
    continue_master,
    find_orphans,
    list_blocked_tasks,
    master_snapshot,
    purge_orphans,
    reset_task_worktree,
    resume_task,
    start_master,
)
from faberflow.state import HumanDecision, MasterPhase, MasterState, TaskStatus
from tests.conftest import FakeSuite, git

SESSION = "proj-alpha-001"


@pytest.fixture
def saver(project: ProjectPaths) -> Iterator[SqliteSaver]:
    with open_checkpointer(project.state_db) as s:
        yield s


@pytest.fixture
def runtime(project: ProjectPaths, fake_suite: FakeSuite) -> Runtime:
    config = load_config(project)
    config.limits.max_green_retries = 2
    return Runtime(project, config, fake_suite)  # type: ignore[arg-type]


def _state(graphs, session: str = SESSION) -> MasterState:
    return MasterState.model_validate(master_snapshot(graphs, session).values)


def _approve_plan(graphs) -> None:
    assert tuple(master_snapshot(graphs, SESSION).next) == (GATE_TASK_APPROVAL,)
    apply_gate_decision(
        graphs, SESSION, "task_approval", HumanDecision(action="approve")
    )
    continue_master(graphs, SESSION)


def test_full_pipeline_with_structural_merge(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    root = runtime.paths.root
    snapshot = start_master(graphs, SESSION, "Add add and mul operations")
    assert tuple(snapshot.next) == (GATE_TASK_APPROVAL,)
    planned = _state(graphs)
    assert planned.phase is MasterPhase.AWAITING_APPROVAL
    assert "chore(faberflow): pre-stub" in git(root, "log", "-1", "--format=%s")
    assert "raise NotImplementedError" in (root / "calc/add.py").read_text()

    _approve_plan(graphs)
    snapshot = master_snapshot(graphs, SESSION)
    assert tuple(snapshot.next) == (GATE_INTEGRATION,)
    state = _state(graphs)
    assert {r.status for r in state.tasks.values()} == {TaskStatus.COMPLETED}
    assert state.merged == ["t-add", "t-mul"]
    assert (
        state.latest_test_result is not None and state.latest_test_result.passed
    )

    integration = Path(state.integration_path)
    registry = (integration / "calc/registry.py").read_text()
    assert (
        "def register_add" in registry and "def register_mul" in registry
    )  # AST merge resolved the conflict
    assert "return a * b" in (integration / "calc/mul.py").read_text()

    apply_gate_decision(
        graphs, SESSION, "integration_decision", HumanDecision(action="approve")
    )
    snapshot = continue_master(graphs, SESSION)
    assert snapshot.next == ()
    final = _state(graphs)
    assert final.phase is MasterPhase.COMPLETED
    assert (
        "mul --> registry" in (integration / "docs/architecture.md").read_text()
    )
    assert "docs(faberflow)" in git(integration, "log", "-1", "--format=%s")

    threads = list_thread_ids(saver)
    assert threads == [
        SESSION,
        f"{SESSION}:task:t-add",
        f"{SESSION}:task:t-mul",
    ]
    logs = runtime.paths.session_logs(SESSION)
    events = [
        json.loads(line)
        for line in (logs / "master.jsonl").read_text().splitlines()
    ]
    assert {"node_start", "node_end", "task_dispatch", "task_settled"} <= {
        e["event"] for e in events
    }
    assert (logs / "phase_green_t-mul.jsonl").is_file()

    orphans = find_orphans(runtime, graphs)
    assert {o.worktree.name for o in orphans} == {
        "t-add",
        "t-mul",
        "_integration",
    }
    purge_orphans(runtime, orphans)
    assert not (runtime.paths.worktrees_dir / SESSION).exists()
    assert "faberflow/proj-alpha-001/integration" in git(
        root, "branch", "--list"
    )


def test_plan_rejection_reverts_stubs_and_replans(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    root = runtime.paths.root
    start_master(graphs, SESSION, "objective")
    apply_gate_decision(
        graphs,
        SESSION,
        "task_approval",
        HumanDecision(action="reject", feedback="smaller tasks"),
    )
    snapshot = continue_master(graphs, SESSION)
    assert tuple(snapshot.next) == (GATE_TASK_APPROVAL,)
    assert ("software_architect", "smaller tasks") in fake_suite.calls
    subjects = git(root, "log", "--format=%s").splitlines()
    assert subjects[1].startswith("Revert") and subjects[0].startswith(
        "chore(faberflow)"
    )


def test_blocked_task_does_not_stop_siblings_and_resumes(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    fake_suite.green_failures["t-mul"] = 10
    start_master(graphs, SESSION, "objective")
    _approve_plan(graphs)

    snapshot = master_snapshot(graphs, SESSION)
    assert tuple(snapshot.next) == (GATE_BLOCKED_TASKS,)
    state = _state(graphs)
    assert state.tasks["t-add"].status is TaskStatus.COMPLETED
    assert state.tasks["t-mul"].status is TaskStatus.BLOCKED

    blocked = list_blocked_tasks(graphs, saver, SESSION)
    assert [(b.task_id, b.node, b.is_interrupt) for b in blocked] == [
        ("t-mul", "human_blocker_gate", True)
    ]
    assert "PhaseGreen attempts" in blocked[0].reason

    fake_suite.green_failures["t-mul"] = 0
    child = resume_task(
        graphs,
        blocked[0],
        HumanDecision(action="retry", feedback="use multiplication"),
    )
    assert child.next == ()
    snapshot = continue_master(graphs, SESSION)
    assert tuple(snapshot.next) == (GATE_INTEGRATION,)
    assert _state(graphs).merged == ["t-add", "t-mul"]


def test_reset_worktree_redispatches_task(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    fake_suite.green_failures["t-mul"] = 10
    start_master(graphs, SESSION, "objective")
    _approve_plan(graphs)
    worktree = runtime.paths.task_worktree(SESSION, "t-mul")
    (worktree / "junk.txt").write_text("half-mutated")

    with pytest.raises(SessionError, match="not part"):
        reset_task_worktree(runtime, graphs, saver, SESSION, "nope")
    with pytest.raises(SessionError, match="already completed"):
        reset_task_worktree(runtime, graphs, saver, SESSION, "t-add")
    reset_task_worktree(runtime, graphs, saver, SESSION, "t-mul")
    assert not worktree.exists()
    assert (
        graphs.task.get_state(
            {"configurable": {"thread_id": f"{SESSION}:task:t-mul"}}
        ).values
        == {}
    )

    fake_suite.green_failures["t-mul"] = 0
    snapshot = continue_master(graphs, SESSION)
    assert tuple(snapshot.next) == (GATE_INTEGRATION,)
    assert not (worktree / "junk.txt").exists()


def test_reset_refused_outside_execution(
    runtime: Runtime, saver: SqliteSaver
) -> None:
    graphs = build_graphs(runtime, saver)
    start_master(graphs, SESSION, "objective")
    with pytest.raises(SessionError, match="only be reset"):
        reset_task_worktree(runtime, graphs, saver, SESSION, "t-add")
    with pytest.raises(SessionError, match="not found"):
        reset_task_worktree(runtime, graphs, saver, "other", "t-add")


def test_unit_test_failures_escalate_after_reconciliation_retries(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    fake_suite.ops = ("add",)
    start_master(graphs, SESSION, "objective")
    # A pre-existing failing test on the base branch only surfaces when the full suite runs on integration.
    root = runtime.paths.root
    (root / "tests" / "test_legacy.py").write_text(
        "def test_legacy():\n    assert False\n"
    )
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "legacy")
    state = _state(graphs)
    graphs.master.update_state(
        {"configurable": {"thread_id": SESSION}},
        {"base_commit": git(root, "rev-parse", "HEAD").strip()},
    )
    assert state.plan is not None
    _approve_plan(graphs)
    snapshot = master_snapshot(graphs, SESSION)
    assert tuple(snapshot.next) == ("gate_human_merge_conflict",)
    final = _state(graphs)
    assert final.reconcile_retries == runtime.limits.max_reconcile_retries
    assert (
        final.merge_conflict is not None
        and "reconciliation attempts" in final.merge_conflict.details
    )
    assert len([c for c in fake_suite.calls if c[0] == "reconciliation"]) == 3

    (Path(final.integration_path) / "tests" / "test_legacy.py").write_text(
        "def test_legacy():\n    assert True\n"
    )
    apply_gate_decision(
        graphs, SESSION, "conflict_decision", HumanDecision(action="resume")
    )
    snapshot = continue_master(graphs, SESSION)
    assert tuple(snapshot.next) == (GATE_INTEGRATION,)
