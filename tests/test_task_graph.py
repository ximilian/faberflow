from __future__ import annotations

import contextvars
import errno
import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from langgraph.checkpoint.sqlite import SqliteSaver

from faberflow import operations
from faberflow.audit import AuditLog
from faberflow.config import load_config
from faberflow.graph import (
    HUMAN_BLOCKER_GATE,
    Runtime,
    build_graphs,
    thread_config,
)
from faberflow.graph.task_graph import (
    EXHAUSTED_CAUSE_NOTES,
    EXHAUSTED_NOTE,
    MAX_NO_EDIT_ATTEMPTS,
    MAX_REPEATED_FAILURES,
    NO_GREEN_EDITS_NOTE,
)
from faberflow.paths import ProjectPaths, task_branch, task_thread_id
from faberflow.persistence import open_checkpointer
from faberflow.provider_errors import ProviderRequestError
from faberflow.state import (
    HumanDecision,
    RecoveryKind,
    RunOutcome,
    TaskRecovery,
    TaskStatus,
    TDDPhase,
    TDDTaskState,
    TestOutcome,
)
from tests.conftest import (
    FakeSuite,
    RunnerFaults,
    add_task,
    contract,
    git,
    invoke_tool,
    plan_for,
    red_test,
    report,
)

SESSION = "s1"


@pytest.fixture
def saver(project: ProjectPaths) -> Iterator[SqliteSaver]:
    with open_checkpointer(project.state_db) as s:
        yield s


@pytest.fixture
def runtime(project: ProjectPaths, fake_suite: FakeSuite) -> Runtime:
    config = load_config(project)
    config.limits.max_red_retries = 2
    config.limits.max_green_retries = 2
    return Runtime(project, config, fake_suite)  # type: ignore[arg-type]


def _prepare(rt: Runtime, op: str) -> tuple[TDDTaskState, dict]:
    root = rt.paths.root
    (root / "calc" / f"{op}.py").write_text(contract(op).symbols[0].code)
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", f"stub {op}")
    task = add_task(f"t-{op}", op)
    worktree = rt.worktrees.ensure(
        rt.paths.task_worktree(SESSION, task.task_id),
        task_branch(SESSION, task.task_id),
        "HEAD",
    )
    state = TDDTaskState(
        session_id=SESSION,
        task=task,
        contracts=[contract(op)],
        test_plan=plan_for(task),
        worktree_path=str(worktree),
        branch=task_branch(SESSION, task.task_id),
    )
    return state, thread_config(task_thread_id(SESSION, task.task_id))


def _run(graph, payload, config) -> None:
    contextvars.Context().run(graph.invoke, payload, config)


def test_happy_path_red_green_refactor(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    state, config = _prepare(runtime, "add")
    _run(graphs.task, state, config)
    snapshot = graphs.task.get_state(config)
    assert snapshot.next == ()
    final = TDDTaskState.model_validate(snapshot.values)
    assert final.status is TaskStatus.COMPLETED and final.phase is TDDPhase.DONE
    assert (
        final.latest_test_result is not None and final.latest_test_result.passed
    )
    assert "tests/test_add.py" in final.file_cache
    worktree = Path(state.worktree_path)
    log = git(worktree, "log", "--format=%s")
    assert "test(t-add): red phase" in log and "feat(t-add): green phase" in log
    assert "return a + b" in (worktree / "calc/add.py").read_text()
    assert [c[0] for c in fake_suite.calls] == [
        "phase_red",
        "phase_green",
        "phase_refactor",
    ]
    logs = runtime.paths.session_logs(SESSION)
    assert (logs / "task_t-add.jsonl").is_file()


def test_red_rejects_tests_that_pass_and_blocks(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    state, config = _prepare(runtime, "add")
    fake_suite.red_mode["t-add"] = "passing"
    _run(graphs.task, state, config)
    snapshot = graphs.task.get_state(config)
    assert snapshot.next == (HUMAN_BLOCKER_GATE,)
    blocked = TDDTaskState.model_validate(snapshot.values)
    assert blocked.status is TaskStatus.BLOCKED and blocked.red_retries == 2
    assert "must fail first" in blocked.feedback

    fake_suite.red_mode["t-add"] = "valid"
    graphs.task.update_state(
        config,
        {
            "human_decision": HumanDecision(
                action="retry", feedback="assert real values"
            )
        },
    )
    assert graphs.task.get_state(config).next == (HUMAN_BLOCKER_GATE,)
    _run(graphs.task, None, config)
    done = TDDTaskState.model_validate(graphs.task.get_state(config).values)
    assert done.status is TaskStatus.COMPLETED


def test_red_rejects_missing_or_unchanged_test_files_without_running_pytest(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    state, config = _prepare(runtime, "add")

    def noop_red(task, contracts, plan, feedback, cfg, audit=None):
        fake_suite.calls.append(("phase_red", task.task_id))
        return report("hallucinated writing tests")

    fake_suite.phase_red = noop_red  # type: ignore[method-assign]
    _run(graphs.task, state, config)
    snapshot = graphs.task.get_state(config)
    assert snapshot.next == (HUMAN_BLOCKER_GATE,)
    blocked = TDDTaskState.model_validate(snapshot.values)
    assert blocked.status is TaskStatus.BLOCKED and blocked.red_retries == 2
    assert blocked.latest_test_result is None
    assert "missing: tests/test_add.py" in blocked.feedback
    assert "write_whole_file" in blocked.feedback
    assert "PhaseRed did not create the declared test files" in (
        blocked.blocker_reason
    )


REACHES_MUL = (
    "import pytest\n\nfrom calc.add import add\nfrom calc.mul import mul\n\n\n"
    '@pytest.mark.case("T1-add")\n'
    "def test_add():\n    assert add(2, 3) == 5\n\n\n"
    '@pytest.mark.case("T1-add")\n'
    "def test_mul():\n    assert mul(2, 3) == 6\n"
)


def _prepare_beside_mul(rt: Runtime) -> tuple[TDDTaskState, dict]:
    """t-add, with calc/mul.py stubbed by a contract another task owns."""
    (rt.paths.root / "calc" / "mul.py").write_text(
        contract("mul").symbols[0].code
    )
    state, config = _prepare(rt, "add")
    contracts = [contract("add"), contract("mul")]
    return state.model_copy(update={"contracts": contracts}), config


def _red_reaching_mul(fake_suite: FakeSuite, times: int) -> list[str]:
    original_red = fake_suite.phase_red
    feedbacks: list[str] = []

    def reaches_mul(task, contracts, plan, feedback, cfg, audit=None):
        feedbacks.append(feedback)
        if len(feedbacks) > times:
            return original_red(task, contracts, plan, feedback, cfg, audit)
        fake_suite.calls.append(("phase_red", task.task_id))
        invoke_tool(
            "write_whole_file",
            cfg,
            filepath="tests/test_add.py",
            content=REACHES_MUL,
        )
        return report("tests written", ["tests/test_add.py"])

    fake_suite.phase_red = reaches_mul  # type: ignore[method-assign]
    return feedbacks


def test_red_rejects_tests_that_reach_another_tasks_stubs(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    """Regression: a facade's red tests ran sibling stubs it cannot fix."""
    graphs = build_graphs(runtime, saver)
    state, config = _prepare_beside_mul(runtime)
    feedbacks = _red_reaching_mul(fake_suite, times=1)
    _run(graphs.task, state, config)

    final = _state_of(graphs.task, config)
    assert final.status is TaskStatus.COMPLETED
    assert final.red_retries == 1
    assert "not-implemented stubs of calc/mul.py" in feedbacks[1]
    log = git(Path(state.worktree_path), "log", "--format=%s")
    assert log.count("red phase") == 1


def test_red_blocks_when_tests_keep_reaching_another_tasks_stubs(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    state, config = _prepare_beside_mul(runtime)
    _red_reaching_mul(fake_suite, times=10)
    _run(graphs.task, state, config)

    assert graphs.task.get_state(config).next == (HUMAN_BLOCKER_GATE,)
    blocked = _state_of(graphs.task, config)
    assert blocked.red_retries == runtime.limits.max_red_retries
    assert "calc/mul.py" in blocked.blocker_reason
    assert "`depends_on`" in blocked.blocker_reason
    assert "red phase" not in git(
        Path(state.worktree_path), "log", "--format=%s"
    )


def test_syntax_error_recovery_injects_error(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    state, config = _prepare(runtime, "add")
    fake_suite.break_syntax["t-add"] = 1
    _run(graphs.task, state, config)
    final = TDDTaskState.model_validate(graphs.task.get_state(config).values)
    assert final.status is TaskStatus.COMPLETED
    recoveries = [c for c in fake_suite.calls if c[0] == "syntax_recovery"]
    assert recoveries == [("syntax_recovery", "t-add:1:calc/add.py")]


def test_syntax_ceiling_routes_to_blocker(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    state, config = _prepare(runtime, "add")
    fake_suite.break_syntax["t-add"] = 1
    fake_suite.fix_syntax = False
    _run(graphs.task, state, config)
    snapshot = graphs.task.get_state(config)
    assert snapshot.next == (HUMAN_BLOCKER_GATE,)
    blocked = TDDTaskState.model_validate(snapshot.values)
    assert blocked.syntax_retries == 3
    assert "Syntax failures >= 3" in blocked.blocker_reason
    assert len([c for c in fake_suite.calls if c[0] == "syntax_recovery"]) == 3

    # Human fixes the file by hand and resumes: verification runs, then refactor.
    worktree = Path(state.worktree_path)
    (worktree / "calc/add.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a + b\n"
    )
    graphs.task.update_state(
        config, {"human_decision": HumanDecision(action="resume")}
    )
    _run(graphs.task, None, config)
    assert (
        TDDTaskState.model_validate(graphs.task.get_state(config).values).status
        is TaskStatus.COMPLETED
    )


def test_green_retry_ceiling_and_abort(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    state, config = _prepare(runtime, "add")
    fake_suite.green_failures["t-add"] = 10
    _run(graphs.task, state, config)
    blocked = TDDTaskState.model_validate(graphs.task.get_state(config).values)
    assert blocked.green_retries == 2 and blocked.status is TaskStatus.BLOCKED
    assert "assert 0 == 5" in blocked.feedback
    graphs.task.update_state(
        config, {"human_decision": HumanDecision(action="abort")}
    )
    _run(graphs.task, None, config)
    snapshot = graphs.task.get_state(config)
    assert snapshot.next == ()
    assert (
        TDDTaskState.model_validate(snapshot.values).status is TaskStatus.FAILED
    )


def test_red_phase_cannot_modify_production_code(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    state, config = _prepare(runtime, "add")
    original_red = fake_suite.phase_red

    def sneaky_red(task, contracts, plan, feedback, cfg, audit=None):
        (Path(cfg["configurable"]["worktree_path"]) / "calc/add.py").write_text(
            "def add(a, b):\n    return 0\n"
        )
        return original_red(task, contracts, plan, feedback, cfg, audit)

    fake_suite.phase_red = sneaky_red  # type: ignore[method-assign]
    _run(graphs.task, state, config)
    final = TDDTaskState.model_validate(graphs.task.get_state(config).values)
    assert final.status is TaskStatus.COMPLETED
    red_commit_files = git(
        Path(state.worktree_path), "show", "--name-only", "--format=", "HEAD~1"
    )
    assert "calc/add.py" not in red_commit_files


@pytest.mark.parametrize("node", ["phase_green", "phase_refactor"])
def test_agent_node_replay_after_crash_does_not_repeat_work(
    runtime: Runtime,
    saver: SqliteSaver,
    fake_suite: FakeSuite,
    monkeypatch: pytest.MonkeyPatch,
    node: str,
) -> None:
    graphs = build_graphs(runtime, saver)
    state, config = _prepare(runtime, "add")
    original = AuditLog.task

    def crash_after(self, task_id, event, **fields):
        if event == "node_end" and fields.get("node") == node:
            raise OSError("crash after the node's side effects")
        return original(self, task_id, event, **fields)

    monkeypatch.setattr(AuditLog, "task", crash_after)
    with pytest.raises(OSError):
        _run(graphs.task, state, config)
    monkeypatch.setattr(AuditLog, "task", original)
    _run(graphs.task, None, config)

    final = TDDTaskState.model_validate(graphs.task.get_state(config).values)
    assert final.status is TaskStatus.COMPLETED
    assert [c[0] for c in fake_suite.calls].count(node) == 1
    subjects = git(Path(state.worktree_path), "log", "--format=%s").split("\n")
    assert len(subjects) == len(set(subjects))


def test_exhausted_run_is_verified_and_its_failure_fed_back(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    state, config = _prepare(runtime, "add")
    fake_suite.green_failures["t-add"] = 1
    original_green = fake_suite.phase_green
    feedbacks: list[str] = []

    def exhausted_green(
        task, contracts, plan, notes, file_cache, feedback, cfg, audit=None
    ):
        feedbacks.append(feedback)
        run = original_green(
            task, contracts, plan, notes, file_cache, feedback, cfg, audit
        )
        run.outcome = RunOutcome.EXHAUSTED
        return run

    fake_suite.phase_green = exhausted_green  # type: ignore[method-assign]
    _run(graphs.task, state, config)

    final = TDDTaskState.model_validate(graphs.task.get_state(config).values)
    # Hitting the tool-call limit is a coding failure, not a human gate.
    assert final.status is TaskStatus.COMPLETED
    assert final.green_retries == 1
    assert len(feedbacks) == 2
    assert feedbacks[1].startswith(EXHAUSTED_NOTE)


def test_exhausted_run_with_a_named_cause_feeds_back_that_cause(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    """A read loop needs different guidance than a plain iteration cap."""
    graphs = build_graphs(runtime, saver)
    state, config = _prepare(runtime, "add")
    fake_suite.green_failures["t-add"] = 1
    original_green = fake_suite.phase_green
    feedbacks: list[str] = []
    stalled = next(iter(EXHAUSTED_CAUSE_NOTES))

    def stalled_green(
        task, contracts, plan, notes, file_cache, feedback, cfg, audit=None
    ):
        feedbacks.append(feedback)
        run = original_green(
            task, contracts, plan, notes, file_cache, feedback, cfg, audit
        )
        run.outcome = RunOutcome.EXHAUSTED
        run.summary = f"No files edited. {stalled}"
        return run

    fake_suite.phase_green = stalled_green  # type: ignore[method-assign]
    _run(graphs.task, state, config)

    final = TDDTaskState.model_validate(graphs.task.get_state(config).values)
    assert final.status is TaskStatus.COMPLETED
    assert len(feedbacks) == 2
    assert feedbacks[1].startswith(EXHAUSTED_CAUSE_NOTES[stalled])
    assert not feedbacks[1].startswith(EXHAUSTED_NOTE)


def test_green_no_edits_prepends_explicit_note_to_feedback(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    state, config = _prepare(runtime, "add")
    original_green = fake_suite.phase_green
    feedbacks: list[str] = []

    def noop_once_green(
        task, contracts, plan, notes, file_cache, feedback, cfg, audit=None
    ):
        feedbacks.append(feedback)
        if len(feedbacks) == 1:
            fake_suite.calls.append(("phase_green", task.task_id))
            return report("No files edited.")
        return original_green(
            task, contracts, plan, notes, file_cache, feedback, cfg, audit
        )

    fake_suite.phase_green = noop_once_green  # type: ignore[method-assign]
    _run(graphs.task, state, config)

    final = TDDTaskState.model_validate(graphs.task.get_state(config).values)
    assert final.status is TaskStatus.COMPLETED
    assert final.green_retries == 1
    assert len(feedbacks) == 2
    assert feedbacks[1].startswith(NO_GREEN_EDITS_NOTE)


def test_green_blocks_after_consecutive_no_edit_attempts(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    """Two attempts that edit nothing mean the tests, not the code, are wrong."""
    graphs = build_graphs(runtime, saver)
    state, config = _prepare(runtime, "add")
    # A generous ceiling proves the no-edit guard fires first.
    runtime.limits.max_green_retries = 5
    fake_suite.green_failures["t-add"] = 10

    def never_edits(
        task, contracts, plan, notes, file_cache, feedback, cfg, audit=None
    ):
        fake_suite.calls.append(("phase_green", task.task_id))
        return report("No files edited.")

    fake_suite.phase_green = never_edits  # type: ignore[method-assign]
    _run(graphs.task, state, config)

    snapshot = graphs.task.get_state(config)
    assert snapshot.next == (HUMAN_BLOCKER_GATE,)
    blocked = TDDTaskState.model_validate(snapshot.values)
    assert blocked.status is TaskStatus.BLOCKED
    assert blocked.no_edit_attempts == MAX_NO_EDIT_ATTEMPTS
    # Blocked well before the green retry ceiling.
    assert blocked.green_retries < runtime.limits.max_green_retries
    assert "edited nothing" in blocked.blocker_reason
    # The stubs are untouched, so this is an exploration failure, not a
    # test/implementation disagreement: the message must not send the human
    # to inspect tests that were never the problem.
    assert blocked.latest_test_result.outcome is TestOutcome.NOT_IMPLEMENTED
    assert "never reached the writing step" in blocked.blocker_reason
    assert "probably disagree" not in blocked.blocker_reason


def test_green_no_edit_blocker_on_assertion_failure_points_at_the_tests(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    """Edited stubs that still fail: the human must look at code and tests."""
    graphs = build_graphs(runtime, saver)
    state, config = _prepare(runtime, "add")
    runtime.limits.max_green_retries = 5
    worktree = Path(state.worktree_path)
    (worktree / "calc" / "add.py").write_text(
        "def add(a: int, b: int) -> int:\n    return 0\n"
    )
    git(worktree, "commit", "-qam", "wrong implementation")

    def never_edits(
        task, contracts, plan, notes, file_cache, feedback, cfg, audit=None
    ):
        fake_suite.calls.append(("phase_green", task.task_id))
        return report("No files edited.")

    fake_suite.phase_green = never_edits  # type: ignore[method-assign]
    _run(graphs.task, state, config)

    blocked = TDDTaskState.model_validate(graphs.task.get_state(config).values)
    assert blocked.status is TaskStatus.BLOCKED
    assert blocked.latest_test_result.outcome is TestOutcome.ASSERTION_FAILURE
    assert "did not amend any test" in blocked.blocker_reason
    assert "never reached the writing step" not in blocked.blocker_reason


def test_green_edit_resets_the_no_edit_streak(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    """One real edit clears the streak, so a later no-edit attempt starts over."""
    graphs = build_graphs(runtime, saver)
    state, config = _prepare(runtime, "add")
    original_green = fake_suite.phase_green
    attempts: list[int] = []

    def noop_then_edit(
        task, contracts, plan, notes, file_cache, feedback, cfg, audit=None
    ):
        attempts.append(len(attempts))
        if len(attempts) == 1:
            fake_suite.calls.append(("phase_green", task.task_id))
            return report("No files edited.")
        return original_green(
            task, contracts, plan, notes, file_cache, feedback, cfg, audit
        )

    fake_suite.phase_green = noop_then_edit  # type: ignore[method-assign]
    _run(graphs.task, state, config)

    final = TDDTaskState.model_validate(graphs.task.get_state(config).values)
    assert final.status is TaskStatus.COMPLETED
    assert final.no_edit_attempts == 0


def test_green_blocks_when_the_same_failure_repeats_despite_edits(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    """Editing but never converging is a deadlock, not progress."""
    graphs = build_graphs(runtime, saver)
    state, config = _prepare(runtime, "add")
    runtime.limits.max_green_retries = 5
    # Every attempt edits the module but leaves the same wrong implementation.
    fake_suite.green_failures["t-add"] = 10
    _run(graphs.task, state, config)

    blocked = TDDTaskState.model_validate(graphs.task.get_state(config).values)
    assert blocked.status is TaskStatus.BLOCKED
    assert blocked.failure_signature
    assert blocked.repeated_failures == MAX_REPEATED_FAILURES
    assert "same test failure repeated" in blocked.blocker_reason
    # The agent did edit, so the no-edit streak never fired.
    assert blocked.no_edit_attempts == 0
    assert blocked.green_retries < runtime.limits.max_green_retries


def test_green_does_not_block_when_the_failure_changes(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    """A different failure each attempt is progress, not a deadlock."""
    graphs = build_graphs(runtime, saver)
    state, config = _prepare(runtime, "add")
    runtime.limits.max_green_retries = 5
    original_green = fake_suite.phase_green
    attempts: list[int] = []

    def noop_then_edit(
        task, contracts, plan, notes, file_cache, feedback, cfg, audit=None
    ):
        attempts.append(len(attempts))
        if len(attempts) == 1:
            fake_suite.calls.append(("phase_green", task.task_id))
            return report("No files edited.")
        return original_green(
            task, contracts, plan, notes, file_cache, feedback, cfg, audit
        )

    fake_suite.phase_green = noop_then_edit  # type: ignore[method-assign]
    _run(graphs.task, state, config)

    final = TDDTaskState.model_validate(graphs.task.get_state(config).values)
    assert final.status is TaskStatus.COMPLETED


def _state_of(graph, config) -> TDDTaskState:
    return TDDTaskState.model_validate(graph.get_state(config).values)


def _decide(graph, config, action: str) -> None:
    graph.update_state(config, {"human_decision": HumanDecision(action=action)})
    _run(graph, None, config)


ALL_AGENTS = ["phase_red", "phase_green", "phase_refactor"]


@pytest.mark.parametrize(
    ("run", "node", "phase"),
    [
        (1, "verify_red", TDDPhase.RED),
        (2, "verify_green", TDDPhase.GREEN),
        (3, "verify_refactor", TDDPhase.REFACTOR),
    ],
)
def test_infra_error_pauses_and_resume_only_reverifies(
    runtime: Runtime,
    saver: SqliteSaver,
    fake_suite: FakeSuite,
    runner_faults: RunnerFaults,
    run: int,
    node: str,
    phase: TDDPhase,
) -> None:
    graph = build_graphs(runtime, saver).task
    state, config = _prepare(runtime, "add")
    runner_faults.infra_on = {run}
    _run(graph, state, config)

    assert graph.get_state(config).next == (HUMAN_BLOCKER_GATE,)
    paused = _state_of(graph, config)
    assert paused.recovery == TaskRecovery(
        kind=RecoveryKind.INFRA, resume_node=node
    )
    assert paused.phase is phase and paused.status is TaskStatus.BLOCKED
    assert "could not start" in paused.blocker_reason
    assert (paused.red_retries, paused.green_retries) == (0, 0)
    agents = [c[0] for c in fake_suite.calls]
    assert agents == ALL_AGENTS[:run]

    # Re-running an agent cannot fix the environment.
    _decide(graph, config, "retry")
    assert graph.get_state(config).next == (HUMAN_BLOCKER_GATE,)
    assert [c[0] for c in fake_suite.calls] == agents

    _decide(graph, config, "resume")
    final = _state_of(graph, config)
    assert final.status is TaskStatus.COMPLETED and final.recovery is None
    assert [c[0] for c in fake_suite.calls] == ALL_AGENTS


SIDE_EFFECT = "\n# written by the test run\n"
PHASE_COMMIT = {
    "verify_red": "red phase",
    "verify_green": "green phase",
    "verify_refactor": "refactor phase",
}


def _append(rel: str):
    def mutate(root: Path) -> None:
        path = root / rel
        path.write_text(
            (path.read_text() if path.exists() else "") + SIDE_EFFECT
        )

    return mutate


def _restore(root: Path, rel: str) -> None:
    content = (root / rel).read_text().removesuffix(SIDE_EFFECT)
    if content:
        (root / rel).write_text(content)
    else:
        (root / rel).unlink()


@pytest.mark.parametrize(
    ("run", "node", "rel"),
    [
        (1, "verify_red", "tests/test_add.py"),
        (2, "verify_green", "tests/test_add.py"),
        (2, "verify_green", "calc/add.py"),
        (2, "verify_green", "pyproject.toml"),
        (3, "verify_refactor", "calc/add.py"),
    ],
)
def test_test_run_side_effects_block_the_phase(
    runtime: Runtime,
    saver: SqliteSaver,
    fake_suite: FakeSuite,
    runner_faults: RunnerFaults,
    run: int,
    node: str,
    rel: str,
) -> None:
    graph = build_graphs(runtime, saver).task
    state, config = _prepare(runtime, "add")
    worktree = Path(state.worktree_path)
    runner_faults.mutate_on = {run: _append(rel)}
    _run(graph, state, config)

    assert graph.get_state(config).next == (HUMAN_BLOCKER_GATE,)
    paused = _state_of(graph, config)
    assert paused.recovery == TaskRecovery(
        kind=RecoveryKind.TEST_MUTATION, resume_node=node
    )
    assert rel in paused.blocker_reason
    assert PHASE_COMMIT[node] not in git(worktree, "log", "--format=%s")
    assert (worktree / rel).read_text().endswith(SIDE_EFFECT)  # evidence kept

    _restore(worktree, rel)
    _decide(graph, config, "resume")
    assert _state_of(graph, config).status is TaskStatus.COMPLETED
    assert "written by the test run" not in git(worktree, "log", "-p")


DOCSTRING = 'def add(a: int, b: int) -> int:\n    """Sum."""\n    return {}\n'


def _refactor_to(fake_suite: FakeSuite, expression: str) -> None:
    def refactor(task, config, audit=None):
        fake_suite.calls.append(("phase_refactor", task.task_id))
        invoke_tool(
            "replace_ast_node",
            config,
            filepath="calc/add.py",
            target_identifier="add",
            new_code=DOCSTRING.format(expression),
        )
        return report("documented add")

    fake_suite.phase_refactor = refactor  # type: ignore[method-assign]


def test_refactor_infra_pause_keeps_the_candidate(
    runtime: Runtime,
    saver: SqliteSaver,
    fake_suite: FakeSuite,
    runner_faults: RunnerFaults,
) -> None:
    graph = build_graphs(runtime, saver).task
    state, config = _prepare(runtime, "add")
    worktree = Path(state.worktree_path)
    _refactor_to(fake_suite, "a + b")
    runner_faults.infra_on = {3}
    _run(graph, state, config)
    assert _state_of(graph, config).recovery is not None
    assert '"""Sum."""' in (worktree / "calc/add.py").read_text()

    _decide(graph, config, "resume")
    final = _state_of(graph, config)
    assert final.status is TaskStatus.COMPLETED
    assert final.summary == "documented add"
    assert "refactor(t-add)" in git(worktree, "log", "-1", "--format=%s")
    assert '"""Sum."""' in git(worktree, "show", "HEAD:calc/add.py")


def test_failing_refactor_is_rolled_back_to_green(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graph = build_graphs(runtime, saver).task
    state, config = _prepare(runtime, "add")
    worktree = Path(state.worktree_path)
    _refactor_to(fake_suite, "a - b")
    _run(graph, state, config)
    final = _state_of(graph, config)
    assert final.status is TaskStatus.COMPLETED
    assert final.summary.startswith("Refactor reverted")
    assert git(worktree, "rev-parse", "HEAD").strip() == final.green_commit
    assert "return a + b" in (worktree / "calc/add.py").read_text()


WIDENED = "def add(a: int, b: int, c: int = 0) -> int:\n    return a + b + c\n"


def test_refactor_changing_a_contract_signature_is_reverted(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graph = build_graphs(runtime, saver).task
    state, config = _prepare(runtime, "add")

    def widen(task, cfg, audit=None):
        fake_suite.calls.append(("phase_refactor", task.task_id))
        invoke_tool(
            "write_whole_file", cfg, filepath="calc/add.py", content=WIDENED
        )
        return report("widened add")

    fake_suite.phase_refactor = widen  # type: ignore[method-assign]
    _run(graph, state, config)
    final = _state_of(graph, config)
    # Tests still pass, but the contract changed: the refactor is undone.
    assert final.summary.startswith("Refactor reverted")
    assert (
        "c: int" not in (Path(state.worktree_path) / "calc/add.py").read_text()
    )


def test_green_breaking_the_interface_is_sent_back_before_tests(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graph = build_graphs(runtime, saver).task
    state, config = _prepare(runtime, "add")
    original_green = fake_suite.phase_green
    feedbacks: list[str] = []

    def widening_green(
        task, contracts, plan, notes, file_cache, feedback, cfg, audit=None
    ):
        feedbacks.append(feedback)
        if len(feedbacks) == 1:
            invoke_tool(
                "write_whole_file", cfg, filepath="calc/add.py", content=WIDENED
            )
            return report("widened")
        return original_green(
            task, contracts, plan, notes, file_cache, feedback, cfg, audit
        )

    fake_suite.phase_green = widening_green  # type: ignore[method-assign]
    _run(graph, state, config)
    final = _state_of(graph, config)
    assert final.status is TaskStatus.COMPLETED
    assert final.green_retries == 1
    assert "broke the module interface" in feedbacks[1]
    assert "contract `add` changed" in feedbacks[1]


def _green_calls(fake_suite: FakeSuite) -> int:
    return sum(c[0] == "phase_green" for c in fake_suite.calls)


def _assert_uncertain_green(graph, config, fake_suite: FakeSuite) -> None:
    assert graph.get_state(config).next == (HUMAN_BLOCKER_GATE,)
    recovery = _state_of(graph, config).recovery
    assert recovery is not None
    assert recovery.kind is RecoveryKind.UNCERTAIN_OPERATION
    assert (recovery.resume_node, recovery.attempt) == ("phase_green", 1)
    # Skipping the interrupted agent is never offered as "resume".
    _decide(graph, config, "resume")
    assert graph.get_state(config).next == (HUMAN_BLOCKER_GATE,)
    assert _green_calls(fake_suite) == 1

    _decide(graph, config, "retry")
    assert _state_of(graph, config).status is TaskStatus.COMPLETED
    assert _green_calls(fake_suite) == 2


def test_interrupted_agent_requires_explicit_retry(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graph = build_graphs(runtime, saver).task
    state, config = _prepare(runtime, "add")
    original = fake_suite.phase_green

    def flaky_green(*args, **kwargs):
        run = original(*args, **kwargs)
        if _green_calls(fake_suite) == 1:
            raise TimeoutError("provider timed out")
        return run

    fake_suite.phase_green = flaky_green  # type: ignore[method-assign]
    _run(graph, state, config)
    assert "TimeoutError" in _state_of(graph, config).blocker_reason
    worktree = Path(state.worktree_path)
    assert "return a + b" in (worktree / "calc/add.py").read_text()
    _assert_uncertain_green(graph, config, fake_suite)


def test_provider_rejection_before_edits_offers_only_retry(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graph = build_graphs(runtime, saver).task
    state, config = _prepare(runtime, "add")
    original = fake_suite.phase_green
    attempts: list[str] = []

    def rejected_green(*args, **kwargs):
        attempts.append("call")
        if len(attempts) == 1:
            raise ProviderRequestError(400, "bad request", effects=False)
        return original(*args, **kwargs)

    fake_suite.phase_green = rejected_green  # type: ignore[method-assign]
    _run(graph, state, config)
    recovery = _state_of(graph, config).recovery
    assert recovery is not None
    assert recovery.kind is RecoveryKind.PROVIDER_REJECTED
    assert graph.get_state(config).next == (HUMAN_BLOCKER_GATE,)

    _decide(graph, config, "resume")
    assert graph.get_state(config).next == (HUMAN_BLOCKER_GATE,)
    assert len(attempts) == 1

    _decide(graph, config, "retry")
    assert _state_of(graph, config).status is TaskStatus.COMPLETED
    assert len(attempts) == 2


def test_lost_completion_record_pauses_instead_of_rerunning(
    runtime: Runtime,
    saver: SqliteSaver,
    fake_suite: FakeSuite,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph = build_graphs(runtime, saver).task
    state, config = _prepare(runtime, "add")
    original = operations._save
    failed: list[str] = []

    def save(path: Path, entries: dict) -> None:
        done = [
            op
            for op, entry in entries.items()
            if ":phase_green:" in op and entry.state == "completed"
        ]
        if done and not failed:
            failed.append(done[0])
            raise OSError(errno.ENOSPC, "No space left on device")
        original(path, entries)

    monkeypatch.setattr(operations, "_save", save)
    with pytest.raises(OSError):
        _run(graph, state, config)
    _run(graph, None, config)
    _assert_uncertain_green(graph, config, fake_suite)


def test_red_rejects_tests_that_do_not_tag_the_planned_cases(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    state, config = _prepare(runtime, "add")
    fake_suite.red_mode["t-add"] = "untagged"
    _run(graphs.task, state, config)

    blocked = _state_of(graphs.task, config)
    assert blocked.status is TaskStatus.BLOCKED
    assert blocked.red_retries == runtime.limits.max_red_retries
    assert "T1-add" in blocked.blocker_reason
    assert "approved test plan" in blocked.blocker_reason
    assert [c[0] for c in fake_suite.calls] == ["phase_red", "phase_red"]


def test_green_continues_from_the_red_turn(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    state, config = _prepare(runtime, "add")
    _run(graphs.task, state, config)

    final = _state_of(graphs.task, config)
    assert final.status is TaskStatus.COMPLETED
    assert final.red_notes and final.tests_commit == final.red_commit
    notes = fake_suite.green_notes[0]
    assert "tests written" in notes
    assert "NotImplementedError" in notes


WRONG_TEST = red_test("add", "assert add(2, 3) == 6")


def _red_writes(fake_suite: FakeSuite, content: str) -> None:
    def red(task, contracts, plan, feedback, cfg, audit=None):
        fake_suite.calls.append(("phase_red", task.task_id))
        invoke_tool(
            "write_whole_file",
            cfg,
            filepath=task.test_files[0],
            content=content,
        )
        return report("tests written")

    fake_suite.phase_red = red  # type: ignore[method-assign]


def test_approved_amendment_fixes_a_wrong_test_within_green(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    state, config = _prepare(runtime, "add")
    _red_writes(fake_suite, WRONG_TEST)
    fake_suite.amend["t-add"] = red_test("add")
    _run(graphs.task, state, config)

    final = _state_of(graphs.task, config)
    assert final.status is TaskStatus.COMPLETED
    assert final.green_retries == 0
    assert final.amendment_review is not None
    assert final.amendment_review.approved
    assert final.tests_commit != final.red_commit
    worktree = Path(state.worktree_path)
    log = git(worktree, "log", "--format=%s")
    assert "test(t-add): amend T1-add" in log
    assert "== 5" in (worktree / "tests/test_add.py").read_text()
    assert [c[0] for c in fake_suite.calls] == [
        "phase_red",
        "phase_green",
        "amendment_review",
        "phase_refactor",
    ]


def test_rejected_amendment_restores_the_accepted_tests(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    state, config = _prepare(runtime, "add")
    _red_writes(fake_suite, WRONG_TEST)
    fake_suite.amend["t-add"] = red_test("add")
    fake_suite.amendment_verdicts = [False]
    _run(graphs.task, state, config)

    blocked = _state_of(graphs.task, config)
    assert blocked.status is TaskStatus.BLOCKED
    worktree = Path(state.worktree_path)
    assert (worktree / "tests/test_add.py").read_text() == WRONG_TEST
    assert "amend" not in git(worktree, "log", "--format=%s")
    assert blocked.amendment_review is not None
    assert not blocked.amendment_review.approved
    assert ("amendment_review", "t-add") in fake_suite.calls


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        ("assert True", "removed all assertions"),
        ("assert add is not None", "no longer fail against the original"),
    ],
)
def test_amendments_that_weaken_the_test_are_rejected_without_review(
    runtime: Runtime,
    saver: SqliteSaver,
    fake_suite: FakeSuite,
    body: str,
    reason: str,
) -> None:
    graphs = build_graphs(runtime, saver)
    state, config = _prepare(runtime, "add")
    fake_suite.green_failures["t-add"] = 1
    fake_suite.amend["t-add"] = red_test("add", body)
    _run(graphs.task, state, config)

    final = _state_of(graphs.task, config)
    # The amendment is discarded; the builder then passes the real test.
    assert final.status is TaskStatus.COMPLETED, final.blocker_reason
    assert final.green_retries == 1
    assert ("amendment_review", "t-add") not in fake_suite.calls
    worktree = Path(state.worktree_path)
    assert (worktree / "tests/test_add.py").read_text() == red_test("add")
    assert "amend" not in git(worktree, "log", "--format=%s")
    log_path = AuditLog(runtime.paths.session_logs(SESSION)).task_path("t-add")
    green_feedback = [
        e
        for e in map(json.loads, log_path.read_text().splitlines())
        if e.get("event") == "amendment_rejected"
    ]
    assert green_feedback and reason in " ".join(green_feedback[0]["reasons"])


def test_skipping_a_test_is_rejected_as_an_amendment(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    state, config = _prepare(runtime, "add")
    fake_suite.green_failures["t-add"] = 1
    fake_suite.amend["t-add"] = red_test("add").replace(
        '@pytest.mark.case("T1-add")\n',
        '@pytest.mark.case("T1-add")\n@pytest.mark.skip\n',
    )
    _run(graphs.task, state, config)

    final = _state_of(graphs.task, config)
    assert final.status is TaskStatus.COMPLETED
    assert ("amendment_review", "t-add") not in fake_suite.calls
    worktree = Path(state.worktree_path)
    assert "skip" not in (worktree / "tests/test_add.py").read_text()


def test_amendment_away_from_the_plan_needs_a_human(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    state, config = _prepare(runtime, "add")
    fake_suite.amend["t-add"] = red_test("add", "assert add(2, 3) == 2 + 3")
    _run(graphs.task, state, config)

    blocked = _state_of(graphs.task, config)
    assert blocked.status is TaskStatus.BLOCKED
    assert "approved test plan" in blocked.blocker_reason
    assert "`5`" in blocked.blocker_reason
    assert ("amendment_review", "t-add") not in fake_suite.calls

    # Resuming keeps the human-approved amendment as the accepted tests.
    _decide(graphs.task, config, "resume")
    final = _state_of(graphs.task, config)
    assert final.status is TaskStatus.COMPLETED
    worktree = Path(state.worktree_path)
    assert final.tests_commit == blocked.amendment_candidate
    assert "2 + 3" in (worktree / "tests/test_add.py").read_text()


def test_retry_after_a_plan_disagreement_discards_the_amendment(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    state, config = _prepare(runtime, "add")
    fake_suite.amend["t-add"] = red_test("add", "assert add(2, 3) == 2 + 3")
    _run(graphs.task, state, config)
    assert _state_of(graphs.task, config).status is TaskStatus.BLOCKED

    _decide(graphs.task, config, "retry")
    final = _state_of(graphs.task, config)
    assert final.status is TaskStatus.COMPLETED
    worktree = Path(state.worktree_path)
    assert (worktree / "tests/test_add.py").read_text() == red_test("add")


def test_unchanged_red_case_cannot_certify_a_weakened_sibling(
    runtime, saver, fake_suite
):
    state, config = _prepare(runtime, "add")
    plan = state.test_plan
    assert plan is not None
    plan.cases.append(
        plan.cases[0].model_copy(update={"case_id": "T2-zero", "expected": "0"})
    )
    sibling = '\n\n@pytest.mark.case("T2-zero")\ndef test_zero():\n    assert add(0, 0) == 0\n'
    _red_writes(fake_suite, red_test("add") + sibling)
    fake_suite.amend["t-add"] = (
        red_test("add", "assert add is not None") + sibling
    )
    graphs = build_graphs(runtime, saver)
    _run(graphs.task, state, config)
    final = _state_of(graphs.task, config)
    assert final.status is TaskStatus.COMPLETED
    assert final.tests_commit == final.red_commit
    assert ("amendment_review", "t-add") not in fake_suite.calls
    events = (
        AuditLog(runtime.paths.session_logs(SESSION))
        .task_path("t-add")
        .read_text()
        .splitlines()
    )
    (control,) = [
        e
        for e in map(json.loads, events)
        if e.get("event") == "test_run"
        and e.get("source") == "verify_amendment"
    ]
    assert control["targets"] == ["tests/test_add.py::test_add"]
    assert control["outcome"] == "passed"


def test_syntax_repair_preserves_pending_amendment(runtime, saver, fake_suite):
    graphs = build_graphs(runtime, saver)
    state, config = _prepare(runtime, "add")
    _red_writes(fake_suite, WRONG_TEST)
    fake_suite.amend["t-add"] = red_test("add")
    fake_suite.break_syntax["t-add"] = 1
    fake_suite.fix_syntax = True
    _run(graphs.task, state, config)
    final = _state_of(graphs.task, config)
    assert final.status is TaskStatus.COMPLETED
    assert final.tests_commit != final.red_commit
    assert ("amendment_review", "t-add") in fake_suite.calls


def test_reviewer_retry_reverifies_changed_candidate(
    runtime, saver, fake_suite, monkeypatch
):
    graphs = build_graphs(runtime, saver)
    state, config = _prepare(runtime, "add")
    _red_writes(fake_suite, WRONG_TEST)
    fake_suite.amend["t-add"] = red_test("add")

    def rejected(*args, **kwargs):
        raise ProviderRequestError(400, "bad request", effects=False)

    monkeypatch.setattr(fake_suite, "amendment_review", rejected)
    _run(graphs.task, state, config)
    paused = _state_of(graphs.task, config)
    assert paused.recovery.resume_node == "review_amendment"
    (Path(state.worktree_path) / state.task.test_files[0]).write_text(
        red_test("add", "assert add(2, 3) == 50")
    )
    _decide(graphs.task, config, "retry")
    changed = _state_of(graphs.task, config)
    assert changed.status is TaskStatus.BLOCKED
    assert changed.amendment_candidate != paused.amendment_candidate
    assert "expected value `5`" in changed.blocker_reason
    assert changed.tests_commit == changed.red_commit


def test_infra_error_in_the_negative_control_pauses_without_a_retry(
    runtime: Runtime,
    saver: SqliteSaver,
    fake_suite: FakeSuite,
    runner_faults: RunnerFaults,
) -> None:
    graphs = build_graphs(runtime, saver)
    state, config = _prepare(runtime, "add")
    _red_writes(fake_suite, WRONG_TEST)
    fake_suite.amend["t-add"] = red_test("add")
    runner_faults.only_in = runtime.paths.repair_worktree(SESSION, "t-add")
    runner_faults.infra_on = {1}
    _run(graphs.task, state, config)

    paused = _state_of(graphs.task, config)
    assert paused.recovery == TaskRecovery(
        kind=RecoveryKind.INFRA, resume_node="verify_amendment"
    )
    assert paused.green_retries == 0

    _decide(graphs.task, config, "resume")
    final = _state_of(graphs.task, config)
    assert final.status is TaskStatus.COMPLETED
    assert "amend T1-add" in git(
        Path(state.worktree_path), "log", "--format=%s"
    )
