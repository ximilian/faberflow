from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from langgraph.checkpoint.sqlite import SqliteSaver

from faberflow.agents import AgentRun
from faberflow.config import load_config
from faberflow.graph import (
    GATE_BLOCKED_TASKS,
    GATE_INTEGRATION,
    GATE_TASK_APPROVAL,
    Runtime,
    build_graphs,
)
from faberflow.paths import ProjectPaths, task_thread_id
from faberflow.persistence import open_checkpointer
from faberflow.replan import (
    PRIOR_ATTEMPT_NOTE,
    kept_tasks,
    reuse_test_plans,
    superseded_branch,
    task_spec_digest,
)
from faberflow.session import (
    BlockedTask,
    SessionError,
    apply_gate_decision,
    continue_master,
    list_blocked_tasks,
    master_snapshot,
    request_replan,
    start_master,
)
from faberflow.state import (
    ArchitecturePlan,
    HumanDecision,
    MasterPhase,
    MasterState,
    RecoveryKind,
    TaskStatus,
)
from tests.conftest import FakeSuite, add_task, contract, git, plan_for

SESSION = "proj-replan"
REASON = "the port cannot tell an unknown id from a deleted one"


@pytest.fixture
def saver(project: ProjectPaths) -> Iterator[SqliteSaver]:
    with open_checkpointer(project.state_db) as s:
        yield s


@pytest.fixture
def runtime(project: ProjectPaths, fake_suite: FakeSuite) -> Runtime:
    config = load_config(project)
    config.limits.max_build_retries = 2
    return Runtime(project, config, fake_suite)  # type: ignore[arg-type]


def _state(graphs) -> MasterState:
    return MasterState.model_validate(master_snapshot(graphs, SESSION).values)


def _approve(graphs) -> None:
    assert tuple(master_snapshot(graphs, SESSION).next) == (GATE_TASK_APPROVAL,)
    apply_gate_decision(
        graphs, SESSION, "task_approval", HumanDecision(action="approve")
    )
    continue_master(graphs, SESSION)


def _plan(*tasks) -> ArchitecturePlan:
    return ArchitecturePlan(
        overview="ops",
        contracts=[contract(t.task_id.removeprefix("t-")) for t in tasks],
        tasks=list(tasks),
    )


def _revise_mul_on_replan(fake_suite: FakeSuite) -> None:
    """The second architect run changes t-mul's criteria only."""
    original = fake_suite.software_architect

    def architect(*args, **kwargs):
        run = original(*args, **kwargs)
        if kwargs.get("previous_plan") is None:
            return run
        assert run.output is not None
        tasks = [
            t.model_copy(update={"acceptance_criteria": ["mul is revised"]})
            if t.task_id == "t-mul"
            else t
            for t in run.output.tasks
        ]
        return AgentRun(output=run.output.model_copy(update={"tasks": tasks}))

    fake_suite.software_architect = architect  # type: ignore[method-assign]


def _blocked_by_plan(graphs, saver, fake_suite) -> BlockedTask:
    fake_suite.roadblocks["t-mul"] = ("plan", REASON)
    start_master(graphs, SESSION, "objective")
    _approve(graphs)
    assert tuple(master_snapshot(graphs, SESSION).next) == (GATE_BLOCKED_TASKS,)
    (blocked,) = list_blocked_tasks(graphs, saver, SESSION)
    assert blocked.task_id == "t-mul"
    return blocked


# ------------------------------------------------------------ pure logic


def test_spec_digest_ignores_prose_but_not_the_contract() -> None:
    plan = _plan(add_task("t-add", "add"))
    reworded = plan.model_copy(
        update={
            "tasks": [
                plan.tasks[0].model_copy(
                    update={"title": "Other", "description": "Reworded."}
                )
            ]
        }
    )
    assert task_spec_digest(plan, "t-add") == task_spec_digest(
        reworded, "t-add"
    )
    changed = contract("add")
    changed.symbols[0].code = changed.symbols[0].code.replace(
        "-> int", "-> str"
    )
    recontracted = plan.model_copy(update={"contracts": [changed]})
    assert task_spec_digest(plan, "t-add") != task_spec_digest(
        recontracted, "t-add"
    )


def test_a_task_is_kept_only_with_its_dependencies() -> None:
    port = add_task("t-add", "add", registry=False)
    user = add_task("t-mul", "mul", registry=False).model_copy(
        update={"depends_on": ["t-add"]}
    )
    old = _plan(port, user)
    tests = [plan_for(t) for t in old.tasks]
    carry = {"t-add": "c-add", "t-mul": "c-mul"}
    assert kept_tasks(old, tests, old, tests, carry) == carry

    revised_port = port.model_copy(update={"signatures": ["def add() -> str"]})
    new = _plan(revised_port, user)
    # The consumer's own spec is unchanged, but its dependency is rebuilt.
    assert kept_tasks(old, tests, new, tests, carry) == {}
    # Only finished tasks can be kept.
    assert kept_tasks(old, tests, old, tests, {"t-add": "c-add"}) == {
        "t-add": "c-add"
    }


def test_unchanged_tasks_keep_their_approved_test_plan() -> None:
    old = _plan(add_task("t-add", "add"), add_task("t-mul", "mul"))
    approved = [plan_for(t) for t in old.tasks]
    replanned = [
        p.model_copy(
            update={
                "cases": [
                    p.cases[0].model_copy(update={"given": "worded anew"})
                ]
            }
        )
        for p in approved
    ]
    new = old.model_copy(
        update={
            "tasks": [
                old.tasks[0],
                old.tasks[1].model_copy(
                    update={"acceptance_criteria": ["mul is revised"]}
                ),
            ]
        }
    )
    reused = reuse_test_plans(old, approved, new, replanned)
    assert reused[0] == approved[0]
    assert reused[1] == replanned[1]


def test_replan_is_offered_only_for_blockers_the_plan_can_cause() -> None:
    untyped = BlockedTask("t", "s:task:t", "human_blocker_gate", True, "r", "")
    assert "replan" in untyped.actions
    for kind in (
        RecoveryKind.PLAN_ROADBLOCK,
        RecoveryKind.ENVIRONMENT_ROADBLOCK,
    ):
        task = BlockedTask(
            "t", "s:task:t", "human_blocker_gate", True, "r", "", kind
        )
        assert "replan" in task.actions
    for kind in (
        RecoveryKind.INFRA,
        RecoveryKind.HALTED,
        RecoveryKind.UNCERTAIN_OPERATION,
        RecoveryKind.PROVIDER_REJECTED,
        RecoveryKind.DEPENDENCY_MERGE,
        RecoveryKind.REVIEW_EXHAUSTED,
    ):
        task = BlockedTask(
            "t", "s:task:t", "human_blocker_gate", True, "r", "", kind
        )
        assert "replan" not in task.actions


# ------------------------------------------------------------ end to end


def test_replan_keeps_finished_work_and_rebuilds_the_blocked_task(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    root = runtime.paths.root
    main_before = git(root, "rev-parse", "main")
    _revise_mul_on_replan(fake_suite)
    blocked = _blocked_by_plan(graphs, saver, fake_suite)
    first = _state(graphs)
    add_commit = first.tasks["t-add"].accepted_commit
    assert add_commit
    # Uncommitted work in the blocked worktree must survive the archive.
    mul_tree = runtime.paths.task_worktree(SESSION, "t-mul")
    (mul_tree / "tests/test_mul.py").write_text("# half-written test\n")

    request_replan(graphs, blocked, "return a result enum from the port")
    snapshot = continue_master(graphs, SESSION)
    assert tuple(snapshot.next) == (GATE_TASK_APPROVAL,)
    state = _state(graphs)

    # The architect revised the previous plan with the blocker and guidance.
    feedback = [c[1] for c in fake_suite.calls if c[0] == "software_architect"]
    assert REASON in feedback[-1]
    assert "return a result enum from the port" in feedback[-1]
    assert fake_suite.previous_plans[-1] is not None
    # Nothing written to the base branch; every worktree archived.
    assert git(root, "rev-parse", "main") == main_before
    prefix = runtime.config.git.branch_prefix
    for name in ("t-add", "t-mul", "_setup"):
        archive = superseded_branch(SESSION, name, 1, prefix)
        assert git(root, "branch", "--list", archive).strip()
    assert not mul_tree.exists()
    archived_mul = state.prior_attempts["t-mul"]
    assert (
        git(root, "show", f"{archived_mul}:tests/test_mul.py")
        == "# half-written test\n"
    )
    assert (
        saver.get_tuple(
            {"configurable": {"thread_id": task_thread_id(SESSION, "t-mul")}}
        )
        is None
    )
    # The unchanged finished task is kept, the revised one rebuilt.
    assert state.replan_kept == {"t-add": add_commit}
    assert state.phase is MasterPhase.AWAITING_APPROVAL
    assert state.replans == 1

    calls_before = len(fake_suite.calls)
    _approve(graphs)
    assert tuple(master_snapshot(graphs, SESSION).next) == (GATE_INTEGRATION,)
    after = fake_suite.calls[calls_before:]
    # t-add was replayed without any agent; t-mul built and reviewed.
    assert ("builder", "t-add") not in after
    assert ("task_review", "t-add") not in after
    assert ("builder", "t-mul") in after and ("task_review", "t-mul") in after
    mul_feedback = [f for t, f in fake_suite.feedbacks if t == "t-mul"][-1]
    assert mul_feedback.startswith(PRIOR_ATTEMPT_NOTE)
    assert "# half-written test" in mul_feedback

    final = _state(graphs)
    assert {r.status for r in final.tasks.values()} == {TaskStatus.COMPLETED}
    assert sorted(final.merged) == ["t-add", "t-mul"]
    log = runtime.paths.session_logs(SESSION) / "task_t-add.jsonl"
    events = [
        json.loads(line)["event"] for line in log.read_text().splitlines()
    ]
    assert "carry_over" in events and "review_carried" in events
    replayed = Path(final.integration_path) / "calc/add.py"
    assert "return a + b" in replayed.read_text()


def test_the_request_carries_the_builders_roadblock_after_a_later_block(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    blocked = _blocked_by_plan(graphs, saver, fake_suite)
    # A resume clears the scratchpad's report; the gate then shows a later
    # symptom, such as a scope check after a human edited another file.
    later = BlockedTask(
        blocked.task_id,
        blocked.thread_id,
        blocked.node,
        True,
        "Changes outside the files this task owns: calc/add.py.",
        "",
    )
    request_replan(graphs, later)
    request = _state(graphs).replan_request
    assert request is not None
    assert request.reason.startswith("Changes outside the files")
    assert REASON in request.reason
    assert "Tried: read the fixture" in request.reason


def test_replan_is_refused_outside_the_blocked_tasks_gate(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    start_master(graphs, SESSION, "objective")
    assert tuple(master_snapshot(graphs, SESSION).next) == (GATE_TASK_APPROVAL,)
    fake = BlockedTask(
        "t-add",
        task_thread_id(SESSION, "t-add"),
        "human_blocker_gate",
        True,
        "r",
        "",
    )
    with pytest.raises(SessionError, match="only be revised while"):
        request_replan(graphs, fake)


def test_a_kept_task_that_no_longer_verifies_goes_to_the_builder(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    _revise_mul_on_replan(fake_suite)
    blocked = _blocked_by_plan(graphs, saver, fake_suite)
    request_replan(graphs, blocked)
    continue_master(graphs, SESSION)
    state = _state(graphs)
    assert "t-add" in state.replan_kept
    # Break the replayed commit: its test now asserts a wrong value.
    commit = state.replan_kept["t-add"]
    bad = git(runtime.paths.root, "show", f"{commit}:tests/test_add.py")
    tree = runtime.paths.root.parent / "bad_add"
    git(
        runtime.paths.root,
        "worktree",
        "add",
        "-q",
        "--detach",
        str(tree),
        commit,
    )
    (tree / "tests/test_add.py").write_text(bad.replace("== 5", "== 6"))
    git(tree, "commit", "-qam", "break")
    broken = git(tree, "rev-parse", "HEAD").strip()
    git(runtime.paths.root, "worktree", "remove", "--force", str(tree))
    graphs.master.update_state(
        {"configurable": {"thread_id": SESSION}},
        {"replan_kept": {"t-add": broken}},
    )

    calls_before = len(fake_suite.calls)
    _approve(graphs)
    after = fake_suite.calls[calls_before:]
    # Verification failed on the replayed files, so the builder repaired it
    # and the normal review ran.
    assert ("builder", "t-add") in after
    assert ("task_review", "t-add") in after
    assert tuple(master_snapshot(graphs, SESSION).next) == (GATE_INTEGRATION,)
