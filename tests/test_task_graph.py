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
from faberflow.graph.task_evidence import run_stub_control
from faberflow.graph.task_graph import (
    EXHAUSTED_CAUSE_NOTES,
    EXHAUSTED_NOTE,
)
from faberflow.paths import (
    PathSecurityError,
    ProjectPaths,
    task_branch,
    task_thread_id,
)
from faberflow.persistence import open_checkpointer
from faberflow.provider_errors import ProviderRequestError
from faberflow.scratchpad import Scratchpad
from faberflow.state import (
    HumanDecision,
    RecoveryKind,
    RunOutcome,
    TaskRecovery,
    TaskStatus,
    TDDTaskState,
)
from tests.conftest import (
    FakeSuite,
    RunnerFaults,
    add_task,
    contract,
    git,
    invoke_tool,
    plan_for,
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
    config.limits.max_build_retries = 2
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


def _state_of(graph, config) -> TDDTaskState:
    return TDDTaskState.model_validate(graph.get_state(config).values)


def _decide(graph, config, action: str, feedback: str = "") -> None:
    graph.update_state(
        config,
        {"human_decision": HumanDecision(action=action, feedback=feedback)},
    )
    _run(graph, None, config)


def _agents(fake_suite: FakeSuite) -> list[str]:
    return [c[0] for c in fake_suite.calls]


def _scratchpad(rt: Runtime) -> Scratchpad:
    return Scratchpad(rt.paths.task_scratchpad(SESSION, "t-add"))


def test_happy_path_one_build_then_review(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    state, config = _prepare(runtime, "add")
    _run(graphs.task, state, config)
    snapshot = graphs.task.get_state(config)
    assert snapshot.next == ()
    final = TDDTaskState.model_validate(snapshot.values)
    assert final.status is TaskStatus.COMPLETED
    assert final.latest_test_result is not None
    assert final.latest_test_result.passed
    assert final.review is not None and final.review.approved
    worktree = Path(state.worktree_path)
    assert "feat(t-add): tdd build" in git(worktree, "log", "--format=%s")
    assert final.build_commit == git(worktree, "rev-parse", "HEAD").strip()
    assert "return a + b" in (worktree / "calc/add.py").read_text()
    assert _agents(fake_suite) == ["builder", "task_review"]
    logs = runtime.paths.session_logs(SESSION)
    assert (logs / "task_t-add.jsonl").is_file()
    # The builder's own `run_tests` ran through the task's test command.
    assert "Outcome: passed" in fake_suite.test_reports[0]


def test_the_scratchpad_lives_outside_the_worktree(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    state, config = _prepare(runtime, "add")
    _run(graphs.task, state, config)
    notes = _scratchpad(runtime)
    assert "batch 1: tests for add written" in notes.sections()["progress"]
    assert not str(notes.path).startswith(state.worktree_path)
    assert git(Path(state.worktree_path), "status", "--porcelain").strip() == ""


def test_ignored_declared_test_blocks_before_review(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    root = runtime.paths.root
    with (root / ".gitignore").open("a") as ignored:
        ignored.write("\ntests/test_add.py\n")
    git(root, "add", ".gitignore")
    git(root, "commit", "-qm", "ignore generated tests")
    graph = build_graphs(runtime, saver).task
    state, config = _prepare(runtime, "add")
    _run(graph, state, config)
    paused = _state_of(graph, config)
    assert paused.status is TaskStatus.BLOCKED
    assert (
        "tests/test_add.py is missing from the Git candidate"
        in paused.blocker_reason
    )
    assert not fake_suite.review_briefs


@pytest.mark.parametrize("commit", [False, True])
def test_human_acceptance_reverifies_changed_work(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite, commit: bool
) -> None:
    graph = build_graphs(runtime, saver).task
    state, config = _prepare(runtime, "add")
    original = fake_suite.task_review
    fake_suite.task_review = lambda *a, **k: report()
    _run(graph, state, config)
    paused = _state_of(graph, config)
    assert paused.recovery.kind is RecoveryKind.REVIEW_EXHAUSTED

    worktree = Path(state.worktree_path)
    with (worktree / "calc/add.py").open("a") as source:
        source.write("\n# human edit\n")
    if commit:
        git(worktree, "commit", "-qam", "human edit")
    fake_suite.task_review = original
    _decide(graph, config, "resume")
    final = _state_of(graph, config)
    assert final.status is TaskStatus.COMPLETED
    assert final.build_commit != paused.build_commit
    assert "# human edit" in fake_suite.review_briefs[-1]


def test_missing_declared_file_is_rejected_even_when_cases_are_covered(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graph = build_graphs(runtime, saver).task
    state, config = _prepare(runtime, "add")
    state.task.test_files.append("tests/test_second.py")
    fake_suite.run_tests = False
    _run(graph, state, config)
    paused = _state_of(graph, config)
    assert paused.status is TaskStatus.BLOCKED
    assert "Missing declared test file: tests/test_second.py" in paused.feedback
    assert not fake_suite.review_briefs


def test_committed_out_of_scope_fix_blocks_on_resume(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graph = build_graphs(runtime, saver).task
    state, config = _prepare(runtime, "add")
    fake_suite.roadblocks["t-add"] = ("environment", "shared fixture")
    _run(graph, state, config)
    worktree = Path(state.worktree_path)
    (worktree / "tests/conftest.py").write_text("# shared fixture\n")
    git(worktree, "add", "tests/conftest.py")
    git(worktree, "commit", "-qm", "human fix")
    _decide(graph, config, "resume")
    paused = _state_of(graph, config)
    assert paused.status is TaskStatus.BLOCKED
    assert (
        "outside the files this task owns: tests/conftest.py"
        in paused.blocker_reason
    )
    assert "faberflow reset --session" in paused.blocker_reason
    assert not fake_suite.review_briefs


def test_stub_control_rejects_directory_alias_in_original_checkout(
    runtime: Runtime,
) -> None:
    root = runtime.paths.root
    (root / "alias").symlink_to("tests", target_is_directory=True)
    git(root, "add", "alias")
    git(root, "commit", "-qm", "test directory alias")
    state, _config = _prepare(runtime, "add")
    worktree = Path(state.worktree_path)
    state.start_commit = git(worktree, "rev-parse", "HEAD").strip()
    state.task.test_files = ["alias/test_example.py"]
    (worktree / "alias").unlink()
    (worktree / "alias").mkdir()
    (worktree / "alias/test_example.py").write_text(
        "def test_example(): pass\n"
    )
    with pytest.raises(PathSecurityError, match="symlink"):
        run_stub_control(runtime, state, runtime.test_runner())
    assert not runtime.paths.repair_worktree(
        SESSION, state.task.task_id
    ).exists()


def test_stub_control_and_expected_values_reach_the_reviewer(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    state, config = _prepare(runtime, "add")
    _run(graphs.task, state, config)
    brief = fake_suite.review_briefs[0]
    assert "### Stub control" in brief
    assert "T1-add: tests/test_add.py::test_add failed on the stubs" in brief
    assert "T1-add: expected `5`" in brief and "asserts it literally" in brief
    assert "### Diff since the task started" in brief
    assert "return a + b" in brief
    final = _state_of(graphs.task, config)
    assert "failed on the stubs" in final.control_evidence
    # The control worktree is disposable.
    assert not runtime.paths.repair_worktree(SESSION, "t-add").exists()


@pytest.mark.parametrize("named_pass", [True, False])
def test_stub_control_only_attributes_named_passes(
    runtime: Runtime,
    saver: SqliteSaver,
    fake_suite: FakeSuite,
    named_pass: bool,
) -> None:
    if named_pass:
        runtime.config.language.test_command += " -rA"
    runtime.limits.max_build_retries = 1  # the review may send it back once
    graphs = build_graphs(runtime, saver)
    state, config = _prepare(runtime, "add")
    fake_suite.test_mode["t-add"] = "passing"
    fake_suite.review_verdicts = [False]
    _run(graphs.task, state, config)
    brief = fake_suite.review_briefs[0]
    assert ("PASSED on the stubs" in brief) is named_pass
    if not named_pass:
        assert "not observed" in brief
    assert "tests/test_add.py::test_add has no real assertion" in brief

    final = _state_of(graphs.task, config)
    # The reviewer sent the builder back once, then approved.
    assert final.status is TaskStatus.COMPLETED
    assert final.build_retries == 1
    assert _agents(fake_suite) == [
        "builder",
        "task_review",
        "builder",
        "task_review",
    ]
    sent_back = fake_suite.feedbacks[1][1]
    assert "An independent review rejected the work" in sent_back
    assert "weakens the case" in sent_back
    # A review rejection is not "the builder ran out of budget".
    assert not sent_back.startswith(EXHAUSTED_NOTE)


def test_fail_fast_control_reports_parameter_failure_but_not_unrun_case(
    runtime: Runtime,
) -> None:
    state, _config = _prepare(runtime, "add")
    root = Path(state.worktree_path)
    state.start_commit = git(root, "rev-parse", "HEAD").strip()
    case = state.test_plan.cases[0]
    state.test_plan.cases.append(
        case.model_copy(update={"case_id": "T2-later"})
    )
    (root / "tests/test_add.py").write_text(
        "import pytest\n"
        '@pytest.mark.case("T1-add")\n'
        '@pytest.mark.parametrize("value", [1, 2])\n'
        "def test_value(value): assert value == 0\n"
        '@pytest.mark.case("T2-later")\n'
        "def test_later(): assert True\n"
    )
    runtime.config.language.test_command += " -x"
    control = run_stub_control(runtime, state, runtime.test_runner())
    assert "test_value failed on the stubs" in control.evidence
    assert "test_later not observed" in control.evidence
    assert "PASSED on the stubs" not in control.evidence


def test_control_leaves_shared_parameter_tags_unattributed(
    runtime: Runtime,
) -> None:
    state, _config = _prepare(runtime, "add")
    root = Path(state.worktree_path)
    path = root / "tests/test_add.py"
    inherited = 'import pytest\n@pytest.mark.case("T1-add")\ndef test_existing(): assert True\n'
    path.write_text(inherited)
    git(root, "add", "tests/test_add.py")
    git(root, "commit", "-qm", "existing case with the same tag")
    state.start_commit = git(root, "rev-parse", "HEAD").strip()
    state.test_plan.cases.append(
        state.test_plan.cases[0].model_copy(update={"case_id": "T2-other"})
    )
    path.write_text(
        inherited + '\n@pytest.mark.parametrize("x", [\n'
        'pytest.param(1, marks=pytest.mark.case("T1-add")),\n'
        'pytest.param(2, marks=pytest.mark.case("T2-other")),\n'
        "])\ndef test_row(x): assert x == 1\n"
    )
    runtime.config.language.test_command += " -rA"
    control = run_stub_control(runtime, state, runtime.test_runner())
    assert (
        control.evidence.count("not observed separately (shared runner ID)")
        == 2
    )
    assert "test_existing" not in control.evidence


def test_failed_tests_send_the_task_back_with_the_output(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    runtime.limits.max_build_retries = 1
    graphs = build_graphs(runtime, saver)
    state, config = _prepare(runtime, "add")
    fake_suite.build_failures["t-add"] = 1
    _run(graphs.task, state, config)
    final = _state_of(graphs.task, config)
    assert final.status is TaskStatus.COMPLETED
    assert final.build_retries == 1
    assert _agents(fake_suite) == ["builder", "builder", "task_review"]
    sent_back = fake_suite.feedbacks[1][1]
    assert "Outcome: assertion_failure" in sent_back
    assert "assert 0 == 5" in sent_back
    # Nothing was committed or reviewed for the failing build.
    log = git(Path(state.worktree_path), "log", "--format=%s")
    assert log.count("feat(t-add): tdd build") == 1


def test_build_retry_ceiling_blocks_and_abort_fails_the_task(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    state, config = _prepare(runtime, "add")
    fake_suite.build_failures["t-add"] = 10
    _run(graphs.task, state, config)
    blocked = _state_of(graphs.task, config)
    assert blocked.build_retries == 2 and blocked.status is TaskStatus.BLOCKED
    assert graphs.task.get_state(config).next == (HUMAN_BLOCKER_GATE,)
    assert "sent back to the builder 2 times" in blocked.blocker_reason
    assert "assert 0 == 5" in blocked.feedback
    assert (
        _agents(fake_suite) == ["builder"] * 3
    )  # initial build and two retries

    _decide(graphs.task, config, "abort")
    snapshot = graphs.task.get_state(config)
    assert snapshot.next == ()
    final = TDDTaskState.model_validate(snapshot.values)
    assert final.status is TaskStatus.FAILED


def test_verification_and_review_share_one_retry(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    runtime.limits.max_build_retries = 1
    fake_suite.build_failures["t-add"] = 1
    fake_suite.review_verdicts = [False]
    graph = build_graphs(runtime, saver).task
    state, config = _prepare(runtime, "add")
    _run(graph, state, config)

    paused = _state_of(graph, config)
    assert paused.status is TaskStatus.BLOCKED
    assert paused.build_retries == 1
    assert "review rejected the work" in paused.feedback
    assert _agents(fake_suite) == ["builder", "builder", "task_review"]


def test_retry_resets_the_budget_and_carries_the_guidance(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    state, config = _prepare(runtime, "add")
    fake_suite.build_failures["t-add"] = 1 + runtime.limits.max_build_retries
    _run(graphs.task, state, config)
    assert _state_of(graphs.task, config).status is TaskStatus.BLOCKED

    _decide(graphs.task, config, "retry", "use plain addition")
    final = _state_of(graphs.task, config)
    assert final.status is TaskStatus.COMPLETED
    assert final.build_retries == 0
    assert fake_suite.feedbacks[-1][1].startswith(
        "Human guidance: use plain addition"
    )


def test_syntax_errors_are_sent_back_to_the_same_builder(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    state, config = _prepare(runtime, "add")
    fake_suite.break_syntax["t-add"] = 1
    _run(graphs.task, state, config)
    final = _state_of(graphs.task, config)
    assert final.status is TaskStatus.COMPLETED
    assert "calc/add.py does not parse" in fake_suite.feedbacks[1][1]
    # There is no separate syntax agent.
    assert _agents(fake_suite) == ["builder", "builder", "task_review"]


def test_untagged_tests_are_sent_back_until_the_task_blocks(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    state, config = _prepare(runtime, "add")
    fake_suite.test_mode["t-add"] = "untagged"
    _run(graphs.task, state, config)
    blocked = _state_of(graphs.task, config)
    assert blocked.status is TaskStatus.BLOCKED
    assert blocked.build_retries == runtime.limits.max_build_retries
    assert "T1-add" in blocked.blocker_reason
    assert "approved test plan" in blocked.blocker_reason
    assert _agents(fake_suite) == ["builder"] * (
        1 + runtime.limits.max_build_retries
    )


def test_the_builder_may_edit_its_tests_between_runs(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    """No accepted-test freeze: a later run rewrites the tests it wrote."""
    graphs = build_graphs(runtime, saver)
    state, config = _prepare(runtime, "add")
    fake_suite.test_mode["t-add"] = "untagged"
    original = fake_suite.builder

    def fixes_its_tags(task, contracts, plan, feedback, cfg, audit=None):
        if fake_suite.feedbacks:
            fake_suite.test_mode[task.task_id] = "valid"
        return original(task, contracts, plan, feedback, cfg, audit)

    fake_suite.builder = fixes_its_tags  # type: ignore[method-assign]
    _run(graphs.task, state, config)
    assert _state_of(graphs.task, config).status is TaskStatus.COMPLETED


@pytest.mark.parametrize(
    ("node", "agent"),
    [("tdd_build", "builder"), ("review_task", "task_review")],
)
def test_agent_node_replay_after_crash_does_not_repeat_work(
    runtime: Runtime,
    saver: SqliteSaver,
    fake_suite: FakeSuite,
    monkeypatch: pytest.MonkeyPatch,
    node: str,
    agent: str,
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

    final = _state_of(graphs.task, config)
    assert final.status is TaskStatus.COMPLETED
    assert _agents(fake_suite).count(agent) == 1
    subjects = git(Path(state.worktree_path), "log", "--format=%s").split("\n")
    assert len(subjects) == len(set(subjects))


def test_exhausted_run_is_verified_and_its_failure_fed_back(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    state, config = _prepare(runtime, "add")
    fake_suite.build_failures["t-add"] = 1
    original = fake_suite.builder

    def exhausted(*args, **kwargs):
        run = original(*args, **kwargs)
        run.outcome = RunOutcome.EXHAUSTED
        return run

    fake_suite.builder = exhausted  # type: ignore[method-assign]
    _run(graphs.task, state, config)

    final = _state_of(graphs.task, config)
    # Hitting a limit is a coding failure, not a human gate.
    assert final.status is TaskStatus.COMPLETED
    assert final.build_retries == 1
    assert fake_suite.feedbacks[1][1].startswith(EXHAUSTED_NOTE)


def test_exhausted_run_with_a_named_cause_feeds_back_that_cause(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    """A read loop needs different guidance than a plain iteration cap."""
    graphs = build_graphs(runtime, saver)
    state, config = _prepare(runtime, "add")
    fake_suite.build_failures["t-add"] = 1
    original = fake_suite.builder
    stalled = next(iter(EXHAUSTED_CAUSE_NOTES))

    def stalled_builder(*args, **kwargs):
        run = original(*args, **kwargs)
        run.outcome = RunOutcome.EXHAUSTED
        run.summary = f"No files edited. {stalled}"
        return run

    fake_suite.builder = stalled_builder  # type: ignore[method-assign]
    _run(graphs.task, state, config)

    final = _state_of(graphs.task, config)
    assert final.status is TaskStatus.COMPLETED
    feedback = fake_suite.feedbacks[1][1]
    assert feedback.startswith(EXHAUSTED_CAUSE_NOTES[stalled])
    assert not feedback.startswith(EXHAUSTED_NOTE)


# ------------------------------------------------------------ roadblocks


@pytest.mark.parametrize(
    ("kind", "recovery"),
    [
        ("environment", RecoveryKind.ENVIRONMENT_ROADBLOCK),
        ("plan", RecoveryKind.PLAN_ROADBLOCK),
    ],
)
def test_a_roadblock_stops_the_task_without_spending_retries(
    runtime: Runtime,
    saver: SqliteSaver,
    fake_suite: FakeSuite,
    kind: str,
    recovery: RecoveryKind,
) -> None:
    graph = build_graphs(runtime, saver).task
    state, config = _prepare(runtime, "add")
    fake_suite.roadblocks["t-add"] = (
        kind,
        "tests/conftest.py imports a module that no longer exists",
    )
    _run(graph, state, config)

    assert graph.get_state(config).next == (HUMAN_BLOCKER_GATE,)
    paused = _state_of(graph, config)
    assert paused.status is TaskStatus.BLOCKED
    assert paused.recovery == TaskRecovery(
        kind=recovery, resume_node="tdd_build"
    )
    assert paused.roadblock is not None and paused.roadblock.kind == kind
    assert "tests/conftest.py imports" in paused.blocker_reason
    assert "Tried: read the fixture" in paused.blocker_reason
    # One build, no verification, no review, no retry spent.
    assert _agents(fake_suite) == ["builder"]
    assert paused.build_retries == 0
    notes = _scratchpad(runtime).sections()["roadblocks"]
    assert f"[{kind}] tests/conftest.py imports" in notes
    log = AuditLog(runtime.paths.session_logs(SESSION)).task_path("t-add")
    events = [json.loads(line) for line in log.read_text().splitlines()]
    assert [e for e in events if e["event"] == "roadblock"]


def test_resuming_after_a_roadblock_builds_again_with_the_scratchpad(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graph = build_graphs(runtime, saver).task
    state, config = _prepare(runtime, "add")
    fake_suite.roadblocks["t-add"] = ("environment", "conftest is broken")
    _run(graph, state, config)

    _decide(graph, config, "resume")
    final = _state_of(graph, config)
    assert final.status is TaskStatus.COMPLETED
    assert final.roadblock is None and final.recovery is None
    assert _agents(fake_suite) == ["builder", "builder", "task_review"]
    sections = _scratchpad(runtime).sections()
    # The report is closed out, and the next run was told so.
    assert "conftest is broken" not in sections["roadblocks"]
    assert (
        "Roadblock resolved: fixed in the worktree by a human"
        in (sections["decisions"])
    )


def test_retrying_after_a_roadblock_passes_the_human_answer_on(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graph = build_graphs(runtime, saver).task
    state, config = _prepare(runtime, "add")
    fake_suite.roadblocks["t-add"] = ("plan", "expected value contradicts AC1")
    _run(graph, state, config)

    _decide(graph, config, "retry", "the criterion is right, keep 5")
    assert _state_of(graph, config).status is TaskStatus.COMPLETED
    assert fake_suite.feedbacks[-1][1].startswith(
        "Human guidance: the criterion is right, keep 5"
    )
    assert "keep 5" in _scratchpad(runtime).sections()["decisions"]


def test_a_stale_roadblock_report_is_not_replayed_into_the_next_run(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graph = build_graphs(runtime, saver).task
    state, config = _prepare(runtime, "add")
    fake_suite.roadblocks["t-add"] = ("environment", "conftest is broken")
    _run(graph, state, config)
    assert _scratchpad(runtime).roadblock() is not None

    _decide(graph, config, "resume")
    assert _scratchpad(runtime).roadblock() is None


# ------------------------------------------------------- review outcomes


def test_review_allowance_exhaustion_lets_a_human_accept_the_work(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graph = build_graphs(runtime, saver).task
    runtime.config.limits.max_build_retries = 5
    state, config = _prepare(runtime, "add")
    fake_suite.review_verdicts = [False, False]
    _run(graph, state, config)

    assert graph.get_state(config).next == (HUMAN_BLOCKER_GATE,)
    paused = _state_of(graph, config)
    assert paused.recovery == TaskRecovery(
        kind=RecoveryKind.REVIEW_EXHAUSTED, resume_node="review_task"
    )
    assert "allowance is exhausted" in paused.blocker_reason
    assert "### Stub control" in paused.blocker_reason
    assert _agents(fake_suite).count("task_review") == 2

    _decide(graph, config, "resume")
    final = _state_of(graph, config)
    assert final.status is TaskStatus.COMPLETED
    assert _agents(fake_suite).count("task_review") == 2


def test_review_allowance_exhaustion_can_send_the_task_back(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graph = build_graphs(runtime, saver).task
    runtime.config.limits.max_build_retries = 5
    state, config = _prepare(runtime, "add")
    fake_suite.review_verdicts = [False, False]
    _run(graph, state, config)

    _decide(graph, config, "retry", "assert the sum, not just the type")
    final = _state_of(graph, config)
    assert final.status is TaskStatus.COMPLETED
    assert fake_suite.feedbacks[-1][1].startswith(
        "Human guidance: assert the sum"
    )


def test_a_review_without_a_verdict_pauses_for_a_human(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    from faberflow.agents import AgentRun

    graph = build_graphs(runtime, saver).task
    state, config = _prepare(runtime, "add")
    fake_suite.task_review = lambda *a, **k: AgentRun(output=None)  # type: ignore[method-assign]
    _run(graph, state, config)

    paused = _state_of(graph, config)
    assert paused.recovery is not None
    assert paused.recovery.kind is RecoveryKind.REVIEW_EXHAUSTED
    assert "no verdict" in paused.blocker_reason


# -------------------------------------------------- pauses and recoveries


@pytest.mark.parametrize("fail_control", [False, True])
def test_infra_error_pauses_and_resume_only_reverifies(
    runtime: Runtime,
    saver: SqliteSaver,
    fake_suite: FakeSuite,
    runner_faults: RunnerFaults,
    fail_control: bool,
) -> None:
    graph = build_graphs(runtime, saver).task
    state, config = _prepare(runtime, "add")
    fake_suite.run_tests = False
    # Run 1 verifies the tests; run 2 is the control against the stubs.
    runner_faults.anywhere = True
    runner_faults.infra_on = {2 if fail_control else 1}
    _run(graph, state, config)

    assert graph.get_state(config).next == (HUMAN_BLOCKER_GATE,)
    paused = _state_of(graph, config)
    assert paused.recovery == TaskRecovery(
        kind=RecoveryKind.INFRA, resume_node="verify_task"
    )
    assert paused.status is TaskStatus.BLOCKED
    assert "could not start" in paused.blocker_reason
    assert paused.build_retries == 0
    assert _agents(fake_suite) == ["builder"]

    # Re-running an agent cannot fix the environment.
    _decide(graph, config, "retry")
    assert graph.get_state(config).next == (HUMAN_BLOCKER_GATE,)
    assert _agents(fake_suite) == ["builder"]

    _decide(graph, config, "resume")
    final = _state_of(graph, config)
    assert final.status is TaskStatus.COMPLETED and final.recovery is None
    assert _agents(fake_suite) == ["builder", "task_review"]


SIDE_EFFECT = "\n# written by the test run\n"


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
    "rel", ["tests/test_add.py", "calc/add.py", "pyproject.toml"]
)
@pytest.mark.parametrize("during_build", [True, False])
def test_test_run_side_effects_block_the_task(
    runtime: Runtime,
    saver: SqliteSaver,
    fake_suite: FakeSuite,
    runner_faults: RunnerFaults,
    rel: str,
    during_build: bool,
) -> None:
    graph = build_graphs(runtime, saver).task
    state, config = _prepare(runtime, "add")
    fake_suite.run_tests = during_build
    worktree = Path(state.worktree_path)
    runner_faults.mutate_on = {1: _append(rel)}
    _run(graph, state, config)

    assert graph.get_state(config).next == (HUMAN_BLOCKER_GATE,)
    paused = _state_of(graph, config)
    assert paused.recovery == TaskRecovery(
        kind=RecoveryKind.TEST_MUTATION,
        resume_node="resume_builder_tests" if during_build else "verify_task",
    )
    assert rel in paused.blocker_reason
    assert "tdd build" not in git(worktree, "log", "--format=%s")
    assert (worktree / rel).read_text().endswith(SIDE_EFFECT)  # evidence kept

    _restore(worktree, rel)
    _decide(graph, config, "resume")
    assert _state_of(graph, config).status is TaskStatus.COMPLETED
    assert "written by the test run" not in git(worktree, "log", "-p")


def test_builder_infra_pause_survives_replay_and_rechecks_selected_files(
    runtime: Runtime,
    saver: SqliteSaver,
    fake_suite: FakeSuite,
    runner_faults: RunnerFaults,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph = build_graphs(runtime, saver).task
    state, config = _prepare(runtime, "add")
    selected = state.task.test_files.copy()
    state.task.test_files.append("tests/test_later.py")
    runner_faults.infra_on = {1, 2}
    original_builder = fake_suite.builder

    def build(task, contracts, plan, feedback, cfg, audit=None):
        fake_suite.calls.append(("builder", task.task_id))
        invoke_tool("run_tests", cfg, files=selected)
        pytest.fail("builder continued after the guard paused its test run")

    fake_suite.builder = build  # type: ignore[method-assign]
    original = AuditLog.task

    def crash_after_node(self, task_id, event, **fields):
        if event == "node_end" and fields.get("node") == "tdd_build":
            raise OSError("crash before checkpoint")
        return original(self, task_id, event, **fields)

    monkeypatch.setattr(AuditLog, "task", crash_after_node)
    with pytest.raises(OSError, match="before checkpoint"):
        _run(graph, state, config)
    monkeypatch.setattr(AuditLog, "task", original)
    runtime.halts.clear(SESSION)
    _run(graph, None, config)
    paused = _state_of(graph, config)
    assert paused.recovery == TaskRecovery(
        kind=RecoveryKind.INFRA, resume_node="resume_builder_tests"
    )
    assert paused.paused_test_files == selected
    assert runtime.halts.reason(SESSION)
    assert runner_faults.runs == 1

    _decide(graph, config, "retry")
    assert runner_faults.runs == 1
    _decide(graph, config, "resume")
    paused = _state_of(graph, config)
    assert paused.status is TaskStatus.BLOCKED and paused.build_retries == 0
    events = [
        json.loads(line)
        for line in (runtime.paths.session_logs(SESSION) / "task_t-add.jsonl")
        .read_text()
        .splitlines()
    ]
    assert [e["targets"] for e in events if e["event"] == "test_run"] == [
        selected,
        selected,
    ]
    assert _agents(fake_suite) == ["builder"]

    # The environment now works, but the selected task test has not even
    # been written yet. That is feedback for the builder, not a coding retry.
    fake_suite.builder = original_builder
    (Path(state.worktree_path) / "tests/test_later.py").write_text(
        "def test_later(): assert 1 + 1 == 2\n"
    )
    _decide(graph, config, "resume")
    final = _state_of(graph, config)
    assert final.status is TaskStatus.COMPLETED and final.build_retries == 0
    assert not final.paused_test_files and not runtime.halts.reason(SESSION)
    assert "Resumed test run:\nOutcome:" in fake_suite.feedbacks[-1][1]


def test_changes_outside_the_owned_files_block_until_reverted(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graph = build_graphs(runtime, saver).task
    state, config = _prepare(runtime, "add")
    original = fake_suite.builder

    def strays(task, contracts, plan, feedback, cfg, audit=None):
        run = original(task, contracts, plan, feedback, cfg, audit)
        (
            Path(cfg["configurable"]["worktree_path"]) / "calc/other.py"
        ).write_text("X = 1\n")
        return run

    fake_suite.builder = strays  # type: ignore[method-assign]
    _run(graph, state, config)

    assert graph.get_state(config).next == (HUMAN_BLOCKER_GATE,)
    paused = _state_of(graph, config)
    assert "calc/other.py" in paused.blocker_reason
    assert paused.recovery is None
    worktree = Path(state.worktree_path)
    (worktree / "calc/other.py").unlink()

    _decide(graph, config, "resume")
    assert _state_of(graph, config).status is TaskStatus.COMPLETED


WIDENED = "def add(a: int, b: int, c: int = 0) -> int:\n    return a + b + c\n"


def test_breaking_the_interface_is_sent_back_before_tests(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graph = build_graphs(runtime, saver).task
    state, config = _prepare(runtime, "add")
    original = fake_suite.builder

    def widening(task, contracts, plan, feedback, cfg, audit=None):
        original(task, contracts, plan, feedback, cfg, audit)
        if len(fake_suite.feedbacks) == 1:
            invoke_tool(
                "write_whole_file", cfg, filepath="calc/add.py", content=WIDENED
            )
        return report("widened")

    fake_suite.builder = widening  # type: ignore[method-assign]
    _run(graph, state, config)
    final = _state_of(graph, config)
    assert final.status is TaskStatus.COMPLETED
    assert final.build_retries == 1
    assert "broke the module interface" in fake_suite.feedbacks[1][1]
    assert "contract `add` changed" in fake_suite.feedbacks[1][1]


def _builds(fake_suite: FakeSuite) -> int:
    return sum(c[0] == "builder" for c in fake_suite.calls)


def _assert_uncertain_build(graph, config, fake_suite: FakeSuite) -> None:
    assert graph.get_state(config).next == (HUMAN_BLOCKER_GATE,)
    recovery = _state_of(graph, config).recovery
    assert recovery is not None
    assert recovery.kind is RecoveryKind.UNCERTAIN_OPERATION
    assert (recovery.resume_node, recovery.attempt) == ("tdd_build", 1)
    # Skipping the interrupted agent is never offered as "resume".
    _decide(graph, config, "resume")
    assert graph.get_state(config).next == (HUMAN_BLOCKER_GATE,)
    assert _builds(fake_suite) == 1

    _decide(graph, config, "retry")
    assert _state_of(graph, config).status is TaskStatus.COMPLETED
    assert _builds(fake_suite) == 2


def test_interrupted_agent_requires_explicit_retry(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graph = build_graphs(runtime, saver).task
    state, config = _prepare(runtime, "add")
    original = fake_suite.builder

    def flaky(*args, **kwargs):
        run = original(*args, **kwargs)
        if _builds(fake_suite) == 1:
            raise TimeoutError("provider timed out")
        return run

    fake_suite.builder = flaky  # type: ignore[method-assign]
    _run(graph, state, config)
    assert "TimeoutError" in _state_of(graph, config).blocker_reason
    worktree = Path(state.worktree_path)
    assert "return a + b" in (worktree / "calc/add.py").read_text()
    _assert_uncertain_build(graph, config, fake_suite)


def test_provider_rejection_before_edits_offers_only_retry(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graph = build_graphs(runtime, saver).task
    state, config = _prepare(runtime, "add")
    original = fake_suite.builder
    attempts: list[str] = []

    def rejected(*args, **kwargs):
        attempts.append("call")
        if len(attempts) == 1:
            raise ProviderRequestError(400, "bad request", effects=False)
        return original(*args, **kwargs)

    fake_suite.builder = rejected  # type: ignore[method-assign]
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
            if ":tdd_build:" in op and entry.state == "completed"
        ]
        if done and not failed:
            failed.append(done[0])
            raise OSError(errno.ENOSPC, "No space left on device")
        original(path, entries)

    monkeypatch.setattr(operations, "_save", save)
    with pytest.raises(OSError):
        _run(graph, state, config)
    _run(graph, None, config)
    _assert_uncertain_build(graph, config, fake_suite)


def test_a_failing_reviewer_provider_pauses_with_retry_only(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graph = build_graphs(runtime, saver).task
    state, config = _prepare(runtime, "add")
    original = fake_suite.task_review
    attempts: list[str] = []

    def rejected(*args, **kwargs):
        attempts.append("call")
        if len(attempts) == 1:
            raise ProviderRequestError(400, "bad request", effects=False)
        return original(*args, **kwargs)

    fake_suite.task_review = rejected  # type: ignore[method-assign]
    _run(graph, state, config)
    recovery = _state_of(graph, config).recovery
    assert recovery == TaskRecovery(
        kind=RecoveryKind.PROVIDER_REJECTED, resume_node="review_task"
    )

    _decide(graph, config, "retry")
    assert _state_of(graph, config).status is TaskStatus.COMPLETED
    assert len(attempts) == 2
    assert _agents(fake_suite).count("builder") == 1


def test_state_has_no_trace_of_the_red_green_pipeline() -> None:
    fields = set(TDDTaskState.model_fields)
    assert not fields & {
        "red_retries",
        "green_retries",
        "syntax_retries",
        "red_commit",
        "tests_commit",
        "accepted_test_digest",
        "red_notes",
        "file_cache",
        "phase",
        "amendments",
        "amendment_review",
    }
