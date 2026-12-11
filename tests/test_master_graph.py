from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest
from langgraph.checkpoint.sqlite import SqliteSaver

from faberflow.agents import AgentRun
from faberflow.audit import INVOCATION, AuditLog
from faberflow.config import load_config
from faberflow.drivers.go_driver import GoToolchainError
from faberflow.graph import (
    GATE_BLOCKED_TASKS,
    GATE_INTEGRATION,
    GATE_MERGE_CONFLICT,
    GATE_TASK_APPROVAL,
    GATE_VERIFICATION,
    Runtime,
    build_graphs,
    master_graph,
)
from faberflow.graph.runtime import MAX_PLAN_ATTEMPTS
from faberflow.harness import TestRunner
from faberflow.paths import ProjectPaths
from faberflow.persistence import list_thread_ids, open_checkpointer
from faberflow.scratchpad import DECISIONS, Scratchpad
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
from faberflow.state import (
    HumanDecision,
    MasterPhase,
    MasterRecovery,
    MasterState,
    ModuleContract,
    RecoveryKind,
    Roadblock,
    RunOutcome,
    SymbolStub,
    TaskStatus,
    TestOutcome,
    TestResult,
)
from faberflow.tools import WriteRestrictedError
from tests.conftest import (
    FakeSuite,
    RunnerFaults,
    git,
    invoke_tool,
    script_architect,
)

SESSION = "proj-alpha-001"


@pytest.fixture
def saver(project: ProjectPaths) -> Iterator[SqliteSaver]:
    with open_checkpointer(project.state_db) as s:
        yield s


@pytest.fixture
def runtime(project: ProjectPaths, fake_suite: FakeSuite) -> Runtime:
    config = load_config(project)
    config.limits.max_build_retries = 2
    return Runtime(project, config, fake_suite)  # type: ignore[arg-type]


def _state(graphs, session: str = SESSION) -> MasterState:
    return MasterState.model_validate(master_snapshot(graphs, session).values)


def _approve_plan(graphs) -> None:
    assert tuple(master_snapshot(graphs, SESSION).next) == (GATE_TASK_APPROVAL,)
    apply_gate_decision(
        graphs, SESSION, "task_approval", HumanDecision(action="approve")
    )
    continue_master(graphs, SESSION)


def _events(runtime: Runtime, name: str = "master.jsonl") -> list[dict]:
    path = runtime.paths.session_logs(SESSION) / name
    return [json.loads(line) for line in path.read_text().splitlines()]


def _of(events: list[dict], kind: str) -> list[dict]:
    return [e for e in events if e["event"] == kind]


def test_full_pipeline_with_structural_merge(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    root = runtime.paths.root
    main_before = git(root, "rev-parse", "main")
    snapshot = start_master(graphs, SESSION, "Add add and mul operations")
    assert tuple(snapshot.next) == (GATE_TASK_APPROVAL,)
    planned = _state(graphs)
    assert planned.phase is MasterPhase.AWAITING_APPROVAL
    assert not (root / "calc/add.py").exists()  # nothing written pre-approval

    _approve_plan(graphs)
    assert git(root, "rev-parse", "main") == main_before
    setup = runtime.paths.setup_worktree(SESSION)
    assert "pre-stub" in git(setup, "log", "-1", "--format=%s")
    assert "raise NotImplementedError" in (setup / "calc/add.py").read_text()
    snapshot = master_snapshot(graphs, SESSION)
    assert tuple(snapshot.next) == (GATE_INTEGRATION,)
    state = _state(graphs)
    assert {r.status for r in state.tasks.values()} == {TaskStatus.COMPLETED}
    assert state.merged == ["t-add", "t-mul"]
    assert (
        state.verified_commit
        == git(Path(state.integration_path), "rev-parse", "HEAD").strip()
    )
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
    assert (logs / "task_t-mul.jsonl").is_file()

    orphans = find_orphans(runtime, graphs)
    assert {o.worktree.name for o in orphans} == {
        "t-add",
        "t-mul",
        "_integration",
        "_setup",
    }
    purge_orphans(runtime, orphans)
    assert not (runtime.paths.worktrees_dir / SESSION).exists()
    purged = _of(_events(runtime), "worktree_purged")
    assert {Path(p["path"]).name for p in purged} == {
        "t-add",
        "t-mul",
        "_integration",
        "_setup",
    }
    assert "faberflow/proj-alpha-001/integration" in git(
        root, "branch", "--list"
    )


def test_plan_rejection_never_touches_the_base_branch(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    root = runtime.paths.root
    main_before = git(root, "rev-parse", "main")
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
    next_feedback = [
        f for name, f in fake_suite.calls if name == "test_planner"
    ][-1]
    assert "smaller tasks" in next_feedback and "T1-add" in next_feedback
    apply_gate_decision(
        graphs, SESSION, "task_approval", HumanDecision(action="abort")
    )
    assert continue_master(graphs, SESSION).next == ()
    assert git(root, "rev-parse", "main") == main_before
    assert git(root, "status", "--porcelain") == ""


def test_setup_replay_after_commit_does_not_duplicate(
    runtime: Runtime,
    saver: SqliteSaver,
    fake_suite: FakeSuite,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graphs = build_graphs(runtime, saver)
    start_master(graphs, SESSION, "objective")
    apply_gate_decision(
        graphs, SESSION, "task_approval", HumanDecision(action="approve")
    )
    original = AuditLog.master

    def crash_after_setup(self, event, **fields):
        if event == "node_end" and fields.get("node") == "phase_setup":
            raise OSError("crash after commit, before checkpoint")
        return original(self, event, **fields)

    monkeypatch.setattr(AuditLog, "master", crash_after_setup)
    with pytest.raises(OSError):
        continue_master(graphs, SESSION)
    setup = runtime.paths.setup_worktree(SESSION)
    first = git(setup, "rev-parse", "HEAD").strip()

    monkeypatch.setattr(AuditLog, "master", original)
    snapshot = continue_master(graphs, SESSION)
    assert tuple(snapshot.next) == (GATE_INTEGRATION,)
    assert git(setup, "rev-parse", "HEAD").strip() == first
    assert _state(graphs).base_commit == first
    subjects = git(setup, "log", "--format=%s").splitlines()
    assert sum("pre-stub" in s for s in subjects) == 1


def test_builder_cannot_step_outside_its_files(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    fake_suite.ops = ("add",)
    original = fake_suite.builder

    def overreaching(task, contracts, plan, feedback, config, audit=None):
        run = original(task, contracts, plan, feedback, config, audit)
        worktree = Path(config["configurable"]["worktree_path"])
        # The tools refuse files the plan did not give this task.
        for rel in ("tests/test_other.py", "calc/mul.py", "pyproject.toml"):
            with pytest.raises(WriteRestrictedError):
                invoke_tool(
                    "write_whole_file",
                    config,
                    filepath=rel,
                    content="def test_add():\n    assert True\n",
                )
        # Out-of-band edits are caught by the change check before any commit.
        (worktree / "calc" / "other.py").write_text("X = 1\n")
        return run

    fake_suite.builder = overreaching  # type: ignore[method-assign]
    start_master(graphs, SESSION, "objective")
    _approve_plan(graphs)
    assert tuple(master_snapshot(graphs, SESSION).next) == (GATE_BLOCKED_TASKS,)
    record = _state(graphs).tasks["t-add"]
    assert record.status is TaskStatus.BLOCKED
    assert "calc/other.py" in record.error
    worktree = runtime.paths.task_worktree(SESSION, "t-add")
    assert "tdd build" not in git(worktree, "log", "--format=%s")


def test_writer_cannot_change_tests_and_approval_binds_commit(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    fake_suite.ops = ("add",)
    original_writer = fake_suite.technical_writer

    def sneaky_writer(plan, requirements, config, audit=None):
        with pytest.raises(WriteRestrictedError):
            invoke_tool(
                "write_whole_file",
                config,
                filepath="tests/test_add.py",
                content="def test_add():\n    assert False\n",
            )
        return original_writer(plan, requirements, config, audit)

    fake_suite.technical_writer = sneaky_writer  # type: ignore[method-assign]
    start_master(graphs, SESSION, "objective")
    _approve_plan(graphs)
    assert tuple(master_snapshot(graphs, SESSION).next) == (GATE_INTEGRATION,)
    state = _state(graphs)
    integration = Path(state.integration_path)
    assert "docs(faberflow)" in git(integration, "log", "-1", "--format=%s")

    # A change after verification invalidates the pending approval.
    (integration / "tests" / "test_add.py").write_text(
        "def test_add():\n    assert False\n"
    )
    git(integration, "commit", "-qam", "break")
    apply_gate_decision(
        graphs, SESSION, "integration_decision", HumanDecision(action="approve")
    )
    snapshot = continue_master(graphs, SESSION)
    assert tuple(snapshot.next) == (GATE_VERIFICATION,)
    final = _state(graphs)
    assert final.phase is not MasterPhase.COMPLETED
    assert final.approved_commit == ""
    assert final.merge_conflict is None
    assert final.latest_test_result is not None
    assert final.latest_test_result.outcome is TestOutcome.ASSERTION_FAILURE


def _fail_integration_runs(
    monkeypatch: pytest.MonkeyPatch, failing: set[int]
) -> list[int]:
    """Make the nth test run in the integration worktree fail; return the runs seen."""
    seen: list[int] = []
    original = TestRunner.run

    def run(self, cwd: Path, targets: list[str]) -> TestResult:
        result = original(self, cwd, targets)
        if Path(cwd).name != "_integration":
            return result
        seen.append(len(seen) + 1)
        if seen[-1] in failing:
            return TestResult(
                command=["pytest"],
                exit_code=1,
                outcome=TestOutcome.ASSERTION_FAILURE,
                output="1 failed",
            )
        return result

    monkeypatch.setattr(TestRunner, "run", run)
    return seen


def test_flaky_final_test_is_rerun_and_passes(
    runtime: Runtime,
    saver: SqliteSaver,
    fake_suite: FakeSuite,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graphs = build_graphs(runtime, saver)
    fake_suite.ops = ("add",)
    # Run 1 is run_unit_tests; run 2 fails once in final_verification.
    seen = _fail_integration_runs(monkeypatch, {2})
    start_master(graphs, SESSION, "objective")
    _approve_plan(graphs)
    assert tuple(master_snapshot(graphs, SESSION).next) == (GATE_INTEGRATION,)
    assert len(seen) == 3
    assert _state(graphs).latest_test_result.passed


def test_persistent_final_failure_goes_to_verification_gate(
    runtime: Runtime,
    saver: SqliteSaver,
    fake_suite: FakeSuite,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graphs = build_graphs(runtime, saver)
    fake_suite.ops = ("add",)
    # Runs 2 and 3 are the two final_verification attempts; both fail.
    _fail_integration_runs(monkeypatch, {2, 3})
    start_master(graphs, SESSION, "objective")
    _approve_plan(graphs)
    assert tuple(master_snapshot(graphs, SESSION).next) == (GATE_VERIFICATION,)
    state = _state(graphs)
    assert state.merge_conflict is None
    assert state.approved_commit == ""

    apply_gate_decision(
        graphs, SESSION, "verification_decision", HumanDecision(action="retry")
    )
    assert tuple(continue_master(graphs, SESSION).next) == (GATE_INTEGRATION,)
    assert _state(graphs).latest_test_result.passed


def test_abort_at_verification_gate_ends_the_session(
    runtime: Runtime,
    saver: SqliteSaver,
    fake_suite: FakeSuite,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graphs = build_graphs(runtime, saver)
    fake_suite.ops = ("add",)
    _fail_integration_runs(monkeypatch, {2, 3})
    start_master(graphs, SESSION, "objective")
    _approve_plan(graphs)
    assert tuple(master_snapshot(graphs, SESSION).next) == (GATE_VERIFICATION,)

    apply_gate_decision(
        graphs, SESSION, "verification_decision", HumanDecision(action="abort")
    )
    continue_master(graphs, SESSION)
    final = _state(graphs)
    assert final.phase is MasterPhase.ABORTED
    assert final.approved_commit == ""


def test_failed_task_prevents_completion(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    fake_suite.build_failures["t-mul"] = 10
    start_master(graphs, SESSION, "objective")
    _approve_plan(graphs)
    blocked = list_blocked_tasks(graphs, saver, SESSION)
    resume_task(graphs, blocked[0], HumanDecision(action="abort"))
    snapshot = continue_master(graphs, SESSION)
    assert snapshot.next == ()
    final = _state(graphs)
    assert final.phase is MasterPhase.ABORTED
    assert "t-mul" in final.error


def test_invalid_plans_are_sent_back_to_the_architect(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    original = fake_suite.software_architect

    def sloppy_architect(*args, **kwargs):
        run = original(*args, **kwargs)
        if len(fake_suite.calls) > 2:
            return run
        plan = run.output
        bad = plan.tasks[0].model_copy(
            update={"mutates_modules": ["pyproject.toml"]}
        )
        return AgentRun(
            output=plan.model_copy(update={"tasks": [bad, *plan.tasks[1:]]})
        )

    fake_suite.software_architect = sloppy_architect  # type: ignore[method-assign]
    start_master(graphs, SESSION, "objective")
    feedback = [c[1] for c in fake_suite.calls if c[0] == "software_architect"]
    assert len(feedback) == 2 and "human-owned" in feedback[1]
    assert tuple(master_snapshot(graphs, SESSION).next) == (GATE_TASK_APPROVAL,)


def test_unstubbed_new_modules_in_plan_are_sent_back_to_the_architect(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    original = fake_suite.software_architect

    def unstubbed_architect(*args, **kwargs):
        run = original(*args, **kwargs)
        if len(fake_suite.calls) > 2:
            return run
        return AgentRun(output=run.output.model_copy(update={"contracts": []}))

    fake_suite.software_architect = unstubbed_architect  # type: ignore[method-assign]
    start_master(graphs, SESSION, "objective")
    feedback = [c[1] for c in fake_suite.calls if c[0] == "software_architect"]
    assert len(feedback) == 2 and "no module contract" in feedback[1]
    assert tuple(master_snapshot(graphs, SESSION).next) == (GATE_TASK_APPROVAL,)


def test_blocked_task_does_not_stop_siblings_and_resumes(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    fake_suite.build_failures["t-mul"] = 10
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
    assert "sent back to the builder 2 times" in blocked[0].reason

    fake_suite.build_failures["t-mul"] = 0
    child = resume_task(
        graphs,
        blocked[0],
        HumanDecision(action="retry", feedback="use multiplication"),
    )
    assert child.next == ()
    (decision,) = _of(_events(runtime, "task_t-mul.jsonl"), "human_decision")
    assert (decision["gate"], decision["action"], decision["feedback"]) == (
        "human_blocker_gate",
        "retry",
        "use multiplication",
    )
    assert "sent back to the builder 2 times" in decision["reason"]
    snapshot = continue_master(graphs, SESSION)
    assert tuple(snapshot.next) == (GATE_INTEGRATION,)
    assert _state(graphs).merged == ["t-add", "t-mul"]


def test_disjoint_tasks_run_in_parallel_and_a_blocked_one_recovers(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    fake_suite.ops = ("add", "mul", "sub", "pow")
    fake_suite.disjoint = True
    fake_suite.register_in_registry = False
    fake_suite.build_failures["t-sub"] = 10
    # The first wave can only pass this barrier if it really runs at once.
    first_wave = threading.Barrier(3, timeout=30)
    lock = threading.Lock()
    flight = {"now": 0, "peak": 0}
    waited: set[str] = set()
    original_builder = fake_suite.builder

    def build(task, *args, **kwargs):
        with lock:
            flight["now"] += 1
            flight["peak"] = max(flight["peak"], flight["now"])
        try:
            # Only a task's first build is part of the wave.
            if task.task_id != "t-pow" and task.task_id not in waited:
                waited.add(task.task_id)
                first_wave.wait()
            return original_builder(task, *args, **kwargs)
        finally:
            with lock:
                flight["now"] -= 1

    fake_suite.builder = build  # type: ignore[method-assign]
    start_master(graphs, SESSION, "objective")
    _approve_plan(graphs)

    assert tuple(master_snapshot(graphs, SESSION).next) == (GATE_BLOCKED_TASKS,)
    assert flight["peak"] == 3  # four ready tasks, capped fan-out of three
    statuses = {t: r.status for t, r in _state(graphs).tasks.items()}
    assert statuses == {
        "t-add": TaskStatus.COMPLETED,
        "t-mul": TaskStatus.COMPLETED,
        "t-sub": TaskStatus.BLOCKED,
        "t-pow": TaskStatus.COMPLETED,
    }
    assert list_thread_ids(saver, f"{SESSION}:task:") == [
        f"{SESSION}:task:t-add",
        f"{SESSION}:task:t-mul",
        f"{SESSION}:task:t-pow",
        f"{SESSION}:task:t-sub",
    ]

    blocked = list_blocked_tasks(graphs, saver, SESSION)
    assert [b.task_id for b in blocked] == ["t-sub"]
    fake_suite.build_failures["t-sub"] = 0
    resume_task(graphs, blocked[0], HumanDecision(action="retry"))
    assert tuple(continue_master(graphs, SESSION).next) == (GATE_INTEGRATION,)
    assert sorted(_state(graphs).merged) == ["t-add", "t-mul", "t-pow", "t-sub"]


def test_reset_worktree_redispatches_task(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    fake_suite.build_failures["t-mul"] = 10
    start_master(graphs, SESSION, "objective")
    _approve_plan(graphs)
    worktree = runtime.paths.task_worktree(SESSION, "t-mul")
    (worktree / "junk.txt").write_text("half-mutated")
    notes = Scratchpad(runtime.paths.task_scratchpad(SESSION, "t-mul"))
    notes.update(DECISIONS, "Reuse the discarded implementation")
    notes.record_roadblock(Roadblock(kind="plan", details="Discarded blocker"))
    sibling = runtime.paths.task_scratchpad(SESSION, "t-add")
    sibling_notes = sibling.read_bytes()
    prior_events = _events(runtime, "task_t-mul.jsonl")

    with pytest.raises(SessionError, match="not part"):
        reset_task_worktree(runtime, graphs, saver, SESSION, "nope")
    with pytest.raises(SessionError, match="already completed"):
        reset_task_worktree(runtime, graphs, saver, SESSION, "t-add")
    archived = reset_task_worktree(runtime, graphs, saver, SESSION, "t-mul")
    assert archived == [f"faberflow-archive/{SESSION}/t-mul/1"]
    assert (
        git(runtime.paths.root, "show", f"{archived[0]}:junk.txt")
        == "half-mutated"
    )
    assert not worktree.exists()
    assert not notes.path.exists() and not notes.roadblock_file.exists()
    assert sibling.read_bytes() == sibling_notes
    assert _events(runtime, "task_t-mul.jsonl") == prior_events
    (reset,) = _of(_events(runtime), "task_reset")
    assert reset["task_id"] == "t-mul" and reset["dirty"] is True
    assert reset["archived"] == archived
    assert "sent back to the builder 2 times" in reset["error"]
    assert (
        graphs.task.get_state(
            {"configurable": {"thread_id": f"{SESSION}:task:t-mul"}}
        ).values
        == {}
    )

    fake_suite.build_failures["t-mul"] = 0
    snapshot = continue_master(graphs, SESSION)
    assert tuple(snapshot.next) == (GATE_INTEGRATION,)
    assert not (worktree / "junk.txt").exists()
    assert notes.path.is_file() and notes.sections()[DECISIONS] == ""
    assert "Discarded blocker" not in notes.render()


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
        {"planning_base": git(root, "rev-parse", "HEAD").strip()},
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


def test_setup_runs_the_suite_before_committing_a_stub(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    """A stub that breaks an existing test is a plan defect, not a merge one.

    Reproduces the incident this change was written for: a contract appended
    names to a module's `__all__` while a pre-existing test asserted the exact
    set, so the setup commit itself was red. Integration then blamed the first
    merged task, and reconciliation could not repair it because the test file
    belongs to a task that had not merged yet and was not writable for it.
    """
    graphs = build_graphs(runtime, saver)
    root = runtime.paths.root
    fake_suite.ops = ("add",)
    # A test pinning calc/registry.py's public API, like the real
    # `test_ui_public_api.py` that exposed this.
    (root / "tests" / "test_registry_api.py").write_text(
        "from calc import registry\n"
        "\n"
        "\n"
        "def test_exports() -> None:\n"
        "    declared = sorted(\n"
        '        d for d in vars(registry) if not d.startswith("_")\n'
        "    )\n"
        "    assert declared == []\n"
    )
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "pin the registry API")
    original = fake_suite.software_architect

    def architect(
        objective,
        context,
        requirements,
        feedback,
        config,
        audit=None,
        previous_plan=None,
    ):
        plan = original(
            objective,
            context,
            requirements,
            feedback,
            config,
            audit,
            previous_plan,
        ).output
        # Every attempt stubs a new public declaration into a module whose
        # public surface a pre-existing test pins.
        plan.contracts.append(
            ModuleContract(
                module_path="calc/registry.py",
                symbols=[
                    SymbolStub(
                        symbol="register_add",
                        code=(
                            "def register_add() -> str:\n"
                            "    raise NotImplementedError\n"
                        ),
                    )
                ],
                exports=["register_add"],
            )
        )
        return AgentRun(output=plan)

    fake_suite.software_architect = architect  # type: ignore[method-assign]
    start_master(graphs, SESSION, "objective")
    # A re-plan is a new plan, so the human approves each attempt; setup keeps
    # sending it back until the setup budget is exhausted.
    for _ in range(MAX_PLAN_ATTEMPTS):
        _approve_plan(graphs)

    # Setup detected the regression on every attempt and exhausted the bounded
    # planning budget rather than committing a red stub.
    paused = _state(graphs)
    assert paused.plan is None
    assert paused.setup_attempts == MAX_PLAN_ATTEMPTS
    assert paused.setup_baseline is not None
    assert paused.setup_baseline.outcome is TestOutcome.PASSED
    assert "test_registry_api.py" in paused.plan_diagnostics
    assert (
        "Stubbed contract modules: `calc/add.py`, `calc/registry.py`"
        in paused.plan_diagnostics
    )
    assert "Keep contracts on other existing modules" in paused.plan_diagnostics
    assert "Already failing before the stubs" not in paused.plan_diagnostics
    # The first plan is cold; each re-plan revises the plan that was refused.
    assert fake_suite.previous_plans[0] is None
    assert all(p is not None for p in fake_suite.previous_plans[1:])
    assert len(fake_suite.previous_plans) == MAX_PLAN_ATTEMPTS
    # Nothing was committed, and nothing was left behind for the next attempt.
    setup = runtime.paths.setup_worktree(SESSION)
    assert git(setup, "log", "-1", "--format=%s").strip() == (
        "pin the registry API"
    )
    assert git(setup, "status", "--porcelain") == ""
    # No task ever started, so the failure was never blamed on one.
    assert not [c for c in fake_suite.calls if c[0] == "builder"]


def test_reconciliation_pauses_when_the_failing_test_belongs_to_an_unmerged_task(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    """Reconciliation must not burn retries on a file it cannot write.

    The shape is the incident this change was written for: a test that exists
    on the base branch passes there, the task that owns it has not merged yet,
    and the task that merged first changed the module the test pins. The
    failing file is therefore still the base version, owned by a queued task,
    and outside the reconciliation write policy.
    """
    graphs = build_graphs(runtime, saver)
    runtime.config.limits.max_reconcile_retries = 3
    fake_suite.ops = ("add", "mul")
    root = runtime.paths.root
    # Base version: the registry is empty. Owned by t-mul (below), which has
    # not merged when the failure first appears.
    (root / "tests" / "test_registry.py").write_text(
        "from calc import registry\n"
        "\n"
        "\n"
        "def test_registry() -> None:\n"
        "    declared = sorted(\n"
        '        d for d in vars(registry) if not d.startswith("_")\n'
        "    )\n"
        "    assert declared == []\n"
    )
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "pin the registry API")
    original_architect = fake_suite.software_architect
    original_builder = fake_suite.builder

    def architect(
        objective,
        context,
        requirements,
        feedback,
        config,
        audit=None,
        previous_plan=None,
    ):
        plan = original_architect(
            objective,
            context,
            requirements,
            feedback,
            config,
            audit,
            previous_plan,
        ).output
        # t-mul owns the pre-existing test, the way ui-facade-exports owned
        # test_ui_public_api.py without depending on the tasks it pinned.
        tasks = [
            task.model_copy(
                update={
                    "test_files": [
                        *task.test_files,
                        "tests/test_registry.py",
                    ]
                }
            )
            if task.task_id == "t-mul"
            else task
            for task in plan.tasks
        ]
        return AgentRun(output=plan.model_copy(update={"tasks": tasks}))

    def build(task, contracts, plan, feedback, config, audit=None):
        run = original_builder(task, contracts, plan, feedback, config, audit)
        if task.task_id == "t-mul":
            # The task updates the test it owns so it passes in its own
            # worktree; the unmerged base version stays in integration.
            invoke_tool(
                "write_whole_file",
                config,
                filepath="tests/test_registry.py",
                content=(
                    "from calc import registry\n"
                    "\n"
                    "\n"
                    "def test_registry() -> None:\n"
                    "    declared = sorted(\n"
                    '        d for d in vars(registry) if not d.startswith("_")\n'
                    "    )\n"
                    '    assert "register_mul" in declared\n'
                ),
            )
        return run

    fake_suite.software_architect = architect  # type: ignore[method-assign]
    fake_suite.builder = build  # type: ignore[method-assign]
    start_master(graphs, SESSION, "objective")
    _approve_plan(graphs)

    paused = _state(graphs)
    assert paused.merge_conflict is not None
    conflict = paused.merge_conflict
    # Attributed to the owning task, not to whichever merge triggered the run.
    assert conflict.task_id == "t-mul"
    assert conflict.files == ["tests/test_registry.py"]
    assert "tests/test_registry.py::test_registry -> t-mul" in conflict.details
    assert "cannot change them" in conflict.details
    # The retry budget was never spent, and no agent was called.
    assert paused.reconcile_retries == 0
    assert _calls(fake_suite, "reconciliation") == 0
    # The pre-existing test passed on the base branch, so setup accepted it.
    assert paused.setup_baseline is not None
    assert paused.setup_baseline.outcome is TestOutcome.PASSED


def _calls(fake_suite: FakeSuite, agent: str) -> int:
    return sum(c[0] == agent for c in fake_suite.calls)


def _resume_conflict(graphs) -> tuple[str, ...]:
    apply_gate_decision(
        graphs, SESSION, "conflict_decision", HumanDecision(action="resume")
    )
    # Recording a decision must not move the paused session by itself.
    assert tuple(master_snapshot(graphs, SESSION).next) == (
        GATE_MERGE_CONFLICT,
    )
    return tuple(continue_master(graphs, SESSION).next)


@pytest.mark.parametrize(
    ("run", "node"), [(1, "run_unit_tests"), (2, "final_verification")]
)
def test_integration_infra_error_pauses_without_repair(
    runtime: Runtime,
    saver: SqliteSaver,
    fake_suite: FakeSuite,
    runner_faults: RunnerFaults,
    run: int,
    node: str,
) -> None:
    graphs = build_graphs(runtime, saver)
    fake_suite.ops = ("add",)
    runner_faults.only_in = runtime.paths.integration_worktree(SESSION)
    runner_faults.infra_on = {run}
    start_master(graphs, SESSION, "objective")
    _approve_plan(graphs)

    assert tuple(master_snapshot(graphs, SESSION).next) == (
        GATE_MERGE_CONFLICT,
    )
    paused = _state(graphs)
    assert paused.recovery == MasterRecovery(
        kind=RecoveryKind.INFRA, resume_node=node
    )
    assert paused.reconcile_retries == 0 and paused.verified_commit == ""
    assert _calls(fake_suite, "reconciliation") == 0
    assert _calls(fake_suite, "technical_writer") == run - 1

    assert _resume_conflict(graphs) == (GATE_INTEGRATION,)
    final = _state(graphs)
    integration = Path(final.integration_path)
    assert final.recovery is None
    assert _calls(fake_suite, "reconciliation") == 0
    assert _calls(fake_suite, "technical_writer") == 1
    assert "human resolution" not in git(integration, "log", "--format=%s")
    assert (
        final.verified_commit == git(integration, "rev-parse", "HEAD").strip()
    )


def test_final_verification_rejects_test_side_effects(
    runtime: Runtime,
    saver: SqliteSaver,
    fake_suite: FakeSuite,
    runner_faults: RunnerFaults,
) -> None:
    graphs = build_graphs(runtime, saver)
    fake_suite.ops = ("add",)
    integration = runtime.paths.integration_worktree(SESSION)
    runner_faults.only_in = integration
    runner_faults.mutate_on = {
        2: lambda root: (root / "calc/registry.py").write_text("tampered\n")
    }
    start_master(graphs, SESSION, "objective")
    _approve_plan(graphs)

    paused = _state(graphs)
    assert paused.recovery == MasterRecovery(
        kind=RecoveryKind.TEST_MUTATION, resume_node="final_verification"
    )
    assert paused.verified_commit == ""
    assert paused.merge_conflict is not None
    assert paused.merge_conflict.files == ["calc/registry.py"]
    head = git(integration, "rev-parse", "HEAD")

    # Never silently commit the side effect on resume.
    assert _resume_conflict(graphs) == (GATE_MERGE_CONFLICT,)
    blocked = _state(graphs)
    assert blocked.merge_conflict is not None
    assert "uncommitted" in blocked.merge_conflict.details
    assert git(integration, "rev-parse", "HEAD") == head

    git(integration, "checkout", "--", "calc/registry.py")
    assert _resume_conflict(graphs) == (GATE_INTEGRATION,)
    assert git(integration, "rev-parse", "HEAD") == head
    assert _calls(fake_suite, "technical_writer") == 1
    assert _state(graphs).verified_commit == head.strip()


def test_interrupted_writer_requires_explicit_retry(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    fake_suite.ops = ("add",)
    original = fake_suite.technical_writer

    def flaky_writer(plan, requirements, config, audit=None):
        run = original(plan, requirements, config, audit)
        if _calls(fake_suite, "technical_writer") == 1:
            raise TimeoutError("provider timed out")
        return run

    fake_suite.technical_writer = flaky_writer  # type: ignore[method-assign]
    start_master(graphs, SESSION, "objective")
    _approve_plan(graphs)

    assert tuple(master_snapshot(graphs, SESSION).next) == (
        GATE_MERGE_CONFLICT,
    )
    paused = _state(graphs)
    assert paused.recovery is not None
    assert paused.recovery.kind is RecoveryKind.UNCERTAIN_OPERATION
    assert paused.recovery.resume_node == "technical_writer"
    assert paused.merge_conflict is not None
    assert "TimeoutError" in paused.merge_conflict.details
    integration = Path(paused.integration_path)
    assert (integration / "docs/architecture.md").is_file()  # edits kept

    assert _resume_conflict(graphs) == (GATE_MERGE_CONFLICT,)
    assert _calls(fake_suite, "technical_writer") == 1
    apply_gate_decision(
        graphs, SESSION, "conflict_decision", HumanDecision(action="retry")
    )
    assert tuple(continue_master(graphs, SESSION).next) == (GATE_INTEGRATION,)
    assert _calls(fake_suite, "technical_writer") == 2


@pytest.mark.parametrize("node", ["business_analyst", "software_architect"])
def test_completed_planning_calls_are_not_repeated_on_replay(
    runtime: Runtime,
    saver: SqliteSaver,
    fake_suite: FakeSuite,
    monkeypatch: pytest.MonkeyPatch,
    node: str,
) -> None:
    graphs = build_graphs(runtime, saver)
    original = AuditLog.master

    def crash_after(self, event, **fields):
        if event == "node_end" and fields.get("node") == node:
            raise OSError("crash before the checkpoint")
        return original(self, event, **fields)

    monkeypatch.setattr(AuditLog, "master", crash_after)
    with pytest.raises(OSError):
        start_master(graphs, SESSION, "objective")
    monkeypatch.setattr(AuditLog, "master", original)
    snapshot = continue_master(graphs, SESSION)
    assert tuple(snapshot.next) == (GATE_TASK_APPROVAL,)
    assert _calls(fake_suite, node) == 1
    assert _state(graphs).plan is not None


def test_failed_read_only_planning_call_reruns_on_continue(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    original = fake_suite.business_analyst

    def flaky_analyst(objective, context, audit=None):
        requirements = original(objective, context, audit)
        if _calls(fake_suite, "business_analyst") == 1:
            raise TimeoutError("provider timed out")
        return requirements

    fake_suite.business_analyst = flaky_analyst  # type: ignore[method-assign]
    with pytest.raises(TimeoutError):
        start_master(graphs, SESSION, "objective")
    snapshot = continue_master(graphs, SESSION)
    assert tuple(snapshot.next) == (GATE_TASK_APPROVAL,)
    assert _calls(fake_suite, "business_analyst") == 2


def _architect_feedback(fake_suite: FakeSuite) -> list[str]:
    return [c[1] for c in fake_suite.calls if c[0] == "software_architect"]


def test_plan_validation_failure_resumes_without_the_architect(
    runtime: Runtime,
    saver: SqliteSaver,
    fake_suite: FakeSuite,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graphs = build_graphs(runtime, saver)
    real = master_graph.plan_errors
    failures: list[str] = []

    def flaky(*args, **kwargs):
        if not failures:
            failures.append("x")
            raise GoToolchainError("go build timed out")
        return real(*args, **kwargs)

    monkeypatch.setattr(master_graph, "plan_errors", flaky)
    with pytest.raises(GoToolchainError):
        start_master(graphs, SESSION, "objective")
    snapshot = continue_master(graphs, SESSION)
    assert tuple(snapshot.next) == (GATE_TASK_APPROVAL,)
    assert len(_architect_feedback(fake_suite)) == 1
    assert _state(graphs).plan_attempts == 0


def test_invalid_plans_get_bounded_feedback(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    script_architect(fake_suite, ["schema", "ownership"])
    start_master(graphs, SESSION, "objective")
    assert tuple(master_snapshot(graphs, SESSION).next) == (GATE_TASK_APPROVAL,)
    feedback = _architect_feedback(fake_suite)
    assert len(feedback) == 3
    assert "at least 1 item" in feedback[1]
    assert "human-owned" in feedback[2] and "at least 1 item" not in feedback[2]
    state = _state(graphs)
    assert state.plan is not None and state.plan_attempts == 0


def test_exhausted_architect_is_told_to_stop_exploring(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    script_architect(fake_suite, ["exhausted", "ownership"])
    start_master(graphs, SESSION, "objective")
    feedback = _architect_feedback(fake_suite)
    assert len(feedback) == 3
    assert "exploration budget" in feedback[1]
    assert "human-owned" in feedback[1]
    # Only the run that actually ran out is told so.
    assert "exploration budget" not in feedback[2]


def test_valid_plan_after_exhaustion_is_accepted(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    script_architect(fake_suite, ["exhausted-valid"])
    start_master(graphs, SESSION, "objective")
    assert len(_architect_feedback(fake_suite)) == 1
    state = _state(graphs)
    assert state.plan is not None and not state.plan_diagnostics


@pytest.mark.parametrize("mode", ["schema", "ownership"])
def test_exhausted_planning_pauses_without_an_approvable_plan(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite, mode: str
) -> None:
    graphs = build_graphs(runtime, saver)
    root = runtime.paths.root
    start_master(graphs, SESSION, "objective")
    script_architect(fake_suite, [mode] * 3)
    apply_gate_decision(
        graphs,
        SESSION,
        "task_approval",
        HumanDecision(action="reject", feedback="smaller tasks"),
    )
    snapshot = continue_master(graphs, SESSION)
    assert tuple(snapshot.next) == (GATE_TASK_APPROVAL,)
    exhausted = _state(graphs)
    assert exhausted.plan is None and exhausted.plan_attempts == 3
    assert exhausted.plan_diagnostics
    assert len(_architect_feedback(fake_suite)) == 4

    # The previously rejected plan can no longer be approved.
    apply_gate_decision(
        graphs, SESSION, "task_approval", HumanDecision(action="approve")
    )
    assert tuple(continue_master(graphs, SESSION).next) == (GATE_TASK_APPROVAL,)
    assert "setup" not in git(root, "branch", "--list")
    assert len(_architect_feedback(fake_suite)) == 4

    apply_gate_decision(
        graphs,
        SESSION,
        "task_approval",
        HumanDecision(action="retry", feedback="one task per op"),
    )
    assert tuple(continue_master(graphs, SESSION).next) == (GATE_TASK_APPROVAL,)
    feedback = _architect_feedback(fake_suite)
    assert len(feedback) == 5 and "one task per op" in feedback[-1]
    # A human retry starts a fresh plan instead of revising the dead one.
    assert fake_suite.previous_plans[-1] is None
    assert _state(graphs).plan is not None
    _approve_plan(graphs)
    assert tuple(master_snapshot(graphs, SESSION).next) == (GATE_INTEGRATION,)


def test_rejected_plan_attempt_is_not_requested_again_on_replay(
    runtime: Runtime,
    saver: SqliteSaver,
    fake_suite: FakeSuite,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graphs = build_graphs(runtime, saver)
    script_architect(fake_suite, ["schema"])
    original = AuditLog.master
    crashed: list[str] = []

    def crash_once(self, event, **fields):
        if (
            event == "node_end"
            and fields.get("node") == "software_architect"
            and not crashed
        ):
            crashed.append("x")
            raise OSError("crash before the checkpoint")
        return original(self, event, **fields)

    monkeypatch.setattr(AuditLog, "master", crash_once)
    with pytest.raises(OSError):
        start_master(graphs, SESSION, "objective")
    snapshot = continue_master(graphs, SESSION)
    assert tuple(snapshot.next) == (GATE_TASK_APPROVAL,)
    assert len(_architect_feedback(fake_suite)) == 2


def test_trail_ties_events_to_checkpoints_commits_and_decisions(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    fake_suite.ops = ("add",)
    start_master(graphs, SESSION, "Add add")
    _approve_plan(graphs)
    apply_gate_decision(
        graphs,
        SESSION,
        "integration_decision",
        HumanDecision(action="approve", feedback="looks right"),
    )
    continue_master(graphs, SESSION)

    master = _events(runtime)
    (start,) = _of(master, "session_start")
    assert start["objective"] == "Add add"
    assert start["config"]["git"]["base_branch"] == "main"
    assert {e["invocation"] for e in master} == {INVOCATION}
    assert all(
        e["thread_id"] == SESSION and isinstance(e["step"], int)
        for e in _of(master, "node_end")
    )
    assert [
        (e["gate"], e["action"], e["feedback"])
        for e in _of(master, "human_decision")
    ] == [
        ("gate_human_task_approval", "approve", ""),
        ("gate_human_integration", "approve", "looks right"),
    ]
    planning = {
        e["source"]: e["operation"] for e in _of(master, "operation_completed")
    }
    assert planning["business_analyst"] == f"{SESSION}:business_analyst:0"
    assert "software_architect" in planning and "technical_writer" in planning
    # Setup verifies the stubs against a pre-stub baseline, so it runs the
    # suite too; every test run must be attributable to its step.
    assert {t["source"] for t in _of(master, "test_run")} == {
        "phase_setup",
        "run_unit_tests",
        "final_verification",
    }

    task = _events(runtime, "task_t-add.jsonl")
    assert {e["thread_id"] for e in _of(task, "node_end")} == {
        f"{SESSION}:task:t-add"
    }
    verify = next(
        e for e in _of(task, "node_start") if e["node"] == "verify_task"
    )
    verified = next(
        e for e in _of(task, "node_end") if e["node"] == "verify_task"
    )
    assert verify["head"] and verify["head"] != verified["head"]  # commit made
    # Attempt counters travel with node_start so the live view can show them.
    # The fixture lowers the build ceiling to 2, so the emitted limit follows.
    assert verify["retries"]["build"] == [0, 2]
    assert verify["retries"]["review"] == [0, 2]
    assert "plan" not in verify["retries"]
    assert verified["update"]["route"] == "review_task"
    run = next(e for e in _of(task, "test_run") if e["source"] == "verify_task")
    assert "1 passed" in run["raw_output"]
    assert run["outcome"] == "passed" and run["targets"] == [
        "tests/test_add.py"
    ]
    worktree = runtime.paths.task_worktree(SESSION, "t-add")
    assert run["operation"] in git(worktree, "log", "--format=%B")
    tools = [e for e in _of(task, "tool_call") if e["source"] == "tdd_build"]
    assert tools
    assert all(
        e["operation"].startswith(f"{SESSION}:t-add:tdd_build:") for e in tools
    )
    # The builder's own test runs are attributed to it, not to verification.
    assert any(e["source"] == "tdd_build" for e in _of(task, "test_run"))

    values = master_snapshot(graphs, SESSION).values
    assert values["latest_test_result"].raw_output == ""


def test_failed_planning_call_leaves_a_traceback(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    original = fake_suite.business_analyst

    def flaky_analyst(objective, context, audit=None):
        requirements = original(objective, context, audit)
        raise TimeoutError("provider timed out")
        return requirements  # pragma: no cover

    fake_suite.business_analyst = flaky_analyst  # type: ignore[method-assign]
    with pytest.raises(TimeoutError):
        start_master(graphs, SESSION, "objective")

    master = _events(runtime)
    (failed,) = _of(master, "operation_failed")
    assert failed["source"] == "business_analyst"
    assert "TimeoutError: provider timed out" in failed["traceback"]
    (error,) = _of(master, "node_error")
    assert error["node"] == "business_analyst"
    assert error["error"] == "TimeoutError: provider timed out"
    assert "Traceback" in error["traceback"] and error["thread_id"] == SESSION


def test_task_crash_is_traced_with_its_traceback(
    runtime: Runtime,
    saver: SqliteSaver,
    fake_suite: FakeSuite,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graphs = build_graphs(runtime, saver)
    fake_suite.ops = ("add",)
    start_master(graphs, SESSION, "objective")
    ensure = runtime.worktrees.ensure

    def failing_ensure(path, *args, **kwargs):
        if path.name == "t-add":
            raise RuntimeError("disk full")
        return ensure(path, *args, **kwargs)

    monkeypatch.setattr(runtime.worktrees, "ensure", failing_ensure)
    _approve_plan(graphs)

    (error,) = _of(_events(runtime), "task_error")
    assert error["task_id"] == "t-add"
    assert error["error"] == "RuntimeError: disk full"
    assert "disk full" in error["traceback"]
    assert _state(graphs).tasks["t-add"].status is TaskStatus.BLOCKED


def test_structural_merge_succeeds_without_git_identity_and_surfaces_stderr(
    runtime: Runtime,
    saver: SqliteSaver,
    fake_suite: FakeSuite,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    root = runtime.paths.root
    git(root, "config", "--unset", "user.name")
    git(root, "config", "--unset", "user.email")
    empty_home = tmp_path / "empty_home"
    empty_home.mkdir()
    monkeypatch.setenv("HOME", str(empty_home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(empty_home))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    for var in (
        "GIT_AUTHOR_NAME",
        "GIT_AUTHOR_EMAIL",
        "GIT_COMMITTER_NAME",
        "GIT_COMMITTER_EMAIL",
        "EMAIL",
    ):
        monkeypatch.delenv(var, raising=False)

    graphs = build_graphs(runtime, saver)
    start_master(graphs, SESSION, "Add add and mul without git config")

    from faberflow import git as ff_git

    real_start_merge = ff_git.start_merge
    fail_once = True

    def flaky_start_merge(cwd: Path, branch: str) -> None:
        nonlocal fail_once
        if fail_once:
            fail_once = False
            raise ff_git.GitError(["merge", branch], 128, "fatal: simulated\n")
        real_start_merge(cwd, branch)

    monkeypatch.setattr(ff_git, "start_merge", flaky_start_merge)
    _approve_plan(graphs)
    assert tuple(master_snapshot(graphs, SESSION).next) == (
        GATE_MERGE_CONFLICT,
    )
    paused = _state(graphs)
    assert paused.merge_conflict is not None
    assert paused.merge_conflict.files == ["<merge failed>"]
    assert (
        paused.merge_conflict.details
        == "git merge failed without file conflicts: fatal: simulated"
    )

    # A branch that advances during the pause must not change the required
    # merge target. Human resolution uses the revision the reviewer accepted.
    task = paused.tasks[paused.current_merge]
    task_tree = Path(task.worktree_path)
    (task_tree / "unreviewed.txt").write_text("late edit\n")
    ff_git.commit_all(task_tree, "late task commit")
    real_start_merge(
        Path(paused.integration_path),
        task.accepted_commit,
    )
    ff_git.commit_merge(
        Path(paused.integration_path), "merge(t-add): integrate"
    )
    assert _resume_conflict(graphs) == (GATE_INTEGRATION,)
    final = _state(graphs)
    assert final.merged == ["t-add", "t-mul"]
    assert not (Path(final.integration_path) / "unreviewed.txt").exists()


def _exhausted_architect(fake_suite: FakeSuite, files: list[str]) -> None:
    """Every tool run ends exhausted with an invalid, stand-in-like plan."""
    original = fake_suite.software_architect

    def architect(*args, **kwargs):
        plan = original(*args, **kwargs).output
        bad = plan.tasks[0].model_copy(
            update={"mutates_modules": ["pyproject.toml"]}
        )
        return AgentRun(
            output=plan.model_copy(update={"tasks": [bad, *plan.tasks[1:]]}),
            outcome=RunOutcome.EXHAUSTED,
            files_read=files,
        )

    fake_suite.software_architect = architect  # type: ignore[method-assign]


def test_exhausted_plan_gets_one_free_toolless_retry_with_the_files_it_read(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    (runtime.paths.root / "notes.txt").write_text("the dashboard lives here\n")
    _exhausted_architect(fake_suite, ["notes.txt", ".venv/lib/x.py"])
    start_master(graphs, SESSION, "objective")

    # The retry is tool-less, fed the project file, and not the dependency.
    (inspected,) = fake_suite.offline_inspected
    assert "the dashboard lives here" in inspected
    assert ".venv" not in inspected
    feedback = _architect_feedback(fake_suite)
    assert "ran out of exploration budget" in feedback[1]
    state = _state(graphs)
    assert state.plan is not None and state.plan_attempts == 0
    assert tuple(master_snapshot(graphs, SESSION).next) == (GATE_TASK_APPROVAL,)


def test_free_retry_is_bounded_and_later_exhaustion_counts(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    (runtime.paths.root / "notes.txt").write_text("x\n")
    _exhausted_architect(fake_suite, ["notes.txt"])
    # The tool-less retry is invalid too (ownership), so it costs an attempt.
    original_offline = fake_suite.software_architect_offline

    def bad_offline(*args, **kwargs):
        plan = original_offline(*args, **kwargs).output
        bad = plan.tasks[0].model_copy(
            update={"mutates_modules": ["pyproject.toml"]}
        )
        return AgentRun(
            output=plan.model_copy(update={"tasks": [bad, *plan.tasks[1:]]})
        )

    fake_suite.software_architect_offline = bad_offline  # type: ignore[method-assign]
    start_master(graphs, SESSION, "objective")

    state = _state(graphs)
    assert state.plan is None and state.plan_attempts == MAX_PLAN_ATTEMPTS
    assert len(fake_suite.offline_inspected) == 1
    assert tuple(master_snapshot(graphs, SESSION).next) == (GATE_TASK_APPROVAL,)


def test_setup_regression_feedback_survives_an_invalid_replan_attempt(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    root = runtime.paths.root
    fake_suite.ops = ("add",)
    (root / "tests" / "test_registry_api.py").write_text(
        "from calc import registry\n"
        "\n"
        "\n"
        "def test_exports() -> None:\n"
        "    declared = sorted(\n"
        '        d for d in vars(registry) if not d.startswith("_")\n'
        "    )\n"
        "    assert declared == []\n"
    )
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "pin the registry API")
    original = fake_suite.software_architect
    step = 0

    def architect(
        objective,
        context,
        requirements,
        feedback,
        config,
        audit=None,
        previous_plan=None,
    ):
        nonlocal step
        step += 1
        plan = original(
            objective,
            context,
            requirements,
            feedback,
            config,
            audit,
            previous_plan,
        ).output
        if step == 1:
            # First plan passes static checks, fails setup (breaks test_exports).
            plan.contracts.append(
                ModuleContract(
                    module_path="calc/registry.py",
                    symbols=[
                        SymbolStub(
                            symbol="register_add",
                            code=(
                                "def register_add() -> str:\n"
                                "    raise NotImplementedError\n"
                            ),
                        )
                    ],
                    exports=["register_add"],
                )
            )
            return AgentRun(output=plan)
        if step == 2:
            # First revision attempt is exhausted and statically invalid.
            bad = plan.tasks[0].model_copy(
                update={"mutates_modules": ["pyproject.toml"]}
            )
            return AgentRun(
                output=plan.model_copy(
                    update={"tasks": [bad, *plan.tasks[1:]]}
                ),
                outcome=RunOutcome.EXHAUSTED,
                files_read=["calc/registry.py"],
            )
        # Offline retry fixes the plan.
        return AgentRun(output=plan)

    fake_suite.software_architect = architect  # type: ignore[method-assign]
    start_master(graphs, SESSION, "objective")
    _approve_plan(graphs)

    feedback = _architect_feedback(fake_suite)
    assert len(feedback) == 3
    # The offline retry still sees both the setup regression and the attempt's
    # own validation errors alongside the previously approved plan.
    assert "test_registry_api.py" in feedback[2]
    assert "ran out of exploration budget" in feedback[2]
    assert "human-owned" in feedback[2]
    assert fake_suite.previous_plans[-1] is not None


def test_orphaned_tasks_from_a_superseded_plan_do_not_block_reconciliation(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    """A plan version abandoned mid-flight must not wedge the session.

    Approving a plan immediately creates a PENDING TaskRecord for each of its
    tasks (`gate_human_task_approval`), before anything is dispatched. If
    `phase_setup` then detects that plan's stubs regress the suite, it reruns
    the architect with feedback and comes back with a *different* plan
    (different task ids) without ever clearing the first plan's task
    records. Those orphaned records stick around forever at PENDING (for
    `faberflow status`'s benefit) and must not be mistaken for outstanding
    work by `dispatch_or_route`/`prepare_reconciliation` once the new plan's
    own tasks are all done.
    """
    graphs = build_graphs(runtime, saver)
    root = runtime.paths.root
    (root / "tests" / "test_registry_api.py").write_text(
        "from calc import registry\n"
        "\n"
        "\n"
        "def test_no_add_registration() -> None:\n"
        '    assert not hasattr(registry, "register_add")\n'
    )
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "pin the registry API")
    original = fake_suite.software_architect
    step = 0

    def architect(
        objective,
        context,
        requirements,
        feedback,
        config,
        audit=None,
        previous_plan=None,
    ):
        nonlocal step
        step += 1
        if step == 1:
            fake_suite.ops = ("add",)
            plan = original(
                objective,
                context,
                requirements,
                feedback,
                config,
                audit,
                previous_plan,
            ).output
            # Breaks test_registry_api.py: phase_setup will detect this as a
            # regression and send the plan back, with t-add's TaskRecord
            # already created and sitting at PENDING.
            plan.contracts.append(
                ModuleContract(
                    module_path="calc/registry.py",
                    symbols=[
                        SymbolStub(
                            symbol="register_add",
                            code=(
                                "def register_add() -> str:\n"
                                "    raise NotImplementedError\n"
                            ),
                        )
                    ],
                    exports=["register_add"],
                )
            )
            return AgentRun(output=plan)
        # The revised plan targets a wholly unrelated operation: none of its
        # task ids overlap with the abandoned t-add task.
        fake_suite.ops = ("mul",)
        plan = original(
            objective,
            context,
            requirements,
            feedback,
            config,
            audit,
            previous_plan,
        ).output
        return AgentRun(output=plan)

    fake_suite.software_architect = architect  # type: ignore[method-assign]
    start_master(graphs, SESSION, "objective")
    _approve_plan(graphs)

    # The regression silently reran the architect and is now waiting on a
    # fresh approval for the unrelated, revised plan.
    assert tuple(master_snapshot(graphs, SESSION).next) == (GATE_TASK_APPROVAL,)
    mid_state = _state(graphs)
    assert [t.task_id for t in mid_state.plan.tasks] == ["t-mul"]
    assert mid_state.tasks["t-add"].status is TaskStatus.PENDING

    _approve_plan(graphs)

    # t-mul is the only task in force; it must run to completion and reach
    # the integration gate instead of looping forever on gate_blocked_tasks
    # because of the orphaned, never-dispatched t-add record.
    assert tuple(master_snapshot(graphs, SESSION).next) == (GATE_INTEGRATION,)
    final = _state(graphs)
    assert final.tasks["t-mul"].status is TaskStatus.COMPLETED
    assert final.merged == ["t-mul"]
    # The abandoned plan's task is still visible for history/audit (`faberflow
    # status` shows it), just no longer able to block progress.
    assert final.tasks["t-add"].status is TaskStatus.PENDING


def test_test_planner_runs_after_the_architect_and_reaches_every_task(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    root = runtime.paths.root
    main_before = git(root, "rev-parse", "main")
    start_master(graphs, SESSION, "Add add and mul operations")
    planned = _state(graphs)
    assert [p.task_id for p in planned.test_plans] == ["t-add", "t-mul"]
    names = [name for name, _ in fake_suite.calls]
    assert names.index("software_architect") < names.index("test_planner")

    _approve_plan(graphs)
    # Setup registers the `case` marker beside the stubs, never on main.
    setup = git(root, "show", f"{_state(graphs).setup_commit}:conftest.py")
    assert "addinivalue_line" in setup and "case(case_id)" in setup
    assert git(root, "rev-parse", "main") == main_before
    worktree = runtime.paths.task_worktree(SESSION, "t-add")
    assert (
        '@pytest.mark.case("T1-add")'
        in (worktree / "tests/test_add.py").read_text()
    )
    assert _state(graphs).phase is not MasterPhase.ABORTED


def test_invalid_test_plans_are_retried_then_block_approval(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    original = fake_suite.test_planner

    def partial(objective, requirements, plan, feedback, config, audit=None):
        run = original(objective, requirements, plan, feedback, config, audit)
        assert run.output is not None
        # Drop the plan of the last task: its criteria are not covered.
        return AgentRun(
            output=run.output.model_copy(
                update={"plans": run.output.plans[:-1]}
            )
        )

    fake_suite.test_planner = partial  # type: ignore[method-assign]
    start_master(graphs, SESSION, "Add add and mul operations")

    state = _state(graphs)
    assert tuple(master_snapshot(graphs, SESSION).next) == (GATE_TASK_APPROVAL,)
    assert state.test_plans == [] and state.plan is not None
    assert "t-mul: no test plan" in state.plan_diagnostics
    planner_calls = [
        f for name, f in fake_suite.calls if name == "test_planner"
    ]
    assert len(planner_calls) == MAX_PLAN_ATTEMPTS
    assert "t-mul: no test plan" in planner_calls[-1]

    # Approval without a valid test plan is refused.
    apply_gate_decision(
        graphs, SESSION, "task_approval", HumanDecision(action="approve")
    )
    continue_master(graphs, SESSION)
    assert tuple(master_snapshot(graphs, SESSION).next) == (GATE_TASK_APPROVAL,)
    assert not _state(graphs).tasks


def test_an_unusable_baseline_suite_aborts_before_any_task_starts(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    """Every task would fail on a conftest none of them owns."""
    root = runtime.paths.root
    (root / "tests" / "conftest.py").write_text("import removed_module\n")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "stale conftest")
    graphs = build_graphs(runtime, saver)
    start_master(graphs, SESSION, "objective")
    _approve_plan(graphs)

    state = _state(graphs)
    assert state.phase is MasterPhase.ABORTED
    assert tuple(master_snapshot(graphs, SESSION).next) == ()
    assert "cannot run (compilation_error)" in state.error
    assert "conftest" in state.error and "removed_module" in state.error
    assert "commit it to main" in state.error
    # No agent ran, no stub was committed, nothing was left half-done.
    assert [c for c in fake_suite.calls if c[0] == "builder"] == []
    setup = runtime.paths.setup_worktree(SESSION)
    assert "pre-stub" not in git(setup, "log", "--format=%s")
    assert git(setup, "status", "--porcelain") == ""
    assert state.setup_baseline is None


def test_setup_dispatches_when_quiet_pytest_reports_only_a_failure_count(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    root = runtime.paths.root
    (root / "tests/test_existing.py").write_text(
        "def test_existing(): assert False\n"
    )
    git(root, "add", "tests/test_existing.py")
    git(root, "commit", "-qm", "existing failing assertion")
    runtime.config.language.test_command += " --tb=no -rN"
    graphs = build_graphs(runtime, saver)
    start_master(graphs, SESSION, "objective")
    _approve_plan(graphs)

    baseline = _state(graphs).setup_baseline
    assert baseline is not None and baseline.failing == []
    assert baseline.outcome is TestOutcome.RUNTIME_ERROR
    assert ("builder", "t-add") in fake_suite.calls


def test_a_baseline_with_one_broken_test_module_is_still_comparable(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    """A collection error that names its test has ids: later runs can diff."""
    root = runtime.paths.root
    (root / "tests" / "test_old.py").write_text("import removed_module\n")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "old broken test")
    graphs = build_graphs(runtime, saver)
    start_master(graphs, SESSION, "objective")
    _approve_plan(graphs)

    state = _state(graphs)
    assert state.phase is not MasterPhase.ABORTED
    assert state.setup_baseline is not None
    assert state.setup_baseline.outcome is TestOutcome.COMPILATION_ERROR
    assert state.setup_baseline.failing == ["tests/test_old.py"]
    assert [c for c in fake_suite.calls if c[0] == "builder"] != []
