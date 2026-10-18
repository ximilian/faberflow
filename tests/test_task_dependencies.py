from __future__ import annotations

import threading
from collections.abc import Iterator
from pathlib import Path

import pytest
from langgraph.checkpoint.sqlite import SqliteSaver

from faberflow import git
from faberflow.config import load_config
from faberflow.graph import (
    GATE_BLOCKED_TASKS,
    GATE_INTEGRATION,
    GATE_TASK_APPROVAL,
    Runtime,
    build_graphs,
)
from faberflow.graph.master_graph import apply_contract_stubs
from faberflow.graph.runtime import HaltRegistry
from faberflow.paths import ProjectPaths
from faberflow.persistence import open_checkpointer
from faberflow.policy import plan_errors
from faberflow.session import (
    apply_gate_decision,
    continue_master,
    list_blocked_tasks,
    master_snapshot,
    resume_task,
    start_master,
)
from faberflow.state import (
    ArchitecturePlan,
    HumanDecision,
    InterfaceContract,
    MasterPhase,
    MasterState,
    RecoveryKind,
    TaskStatus,
)
from tests.conftest import FakeSuite, RunnerFaults, add_task, contract

SESSION = "deps-001"


@pytest.fixture
def saver(project: ProjectPaths) -> Iterator[SqliteSaver]:
    with open_checkpointer(project.state_db) as s:
        yield s


@pytest.fixture
def runtime(project: ProjectPaths, fake_suite: FakeSuite) -> Runtime:
    config = load_config(project)
    config.limits.max_green_retries = 2
    return Runtime(project, config, fake_suite)  # type: ignore[arg-type]


def _state(graphs) -> MasterState:
    return MasterState.model_validate(master_snapshot(graphs, SESSION).values)


def _next(graphs) -> tuple[str, ...]:
    return tuple(master_snapshot(graphs, SESSION).next)


def _approve(graphs) -> None:
    assert _next(graphs) == (GATE_TASK_APPROVAL,)
    apply_gate_decision(
        graphs, SESSION, "task_approval", HumanDecision(action="approve")
    )
    continue_master(graphs, SESSION)


def _depend_mul_on_add(fake_suite: FakeSuite) -> None:
    original = fake_suite.software_architect

    def architect(*args, **kwargs) -> ArchitecturePlan:
        plan = original(*args, **kwargs)
        tasks = [
            t.model_copy(update={"depends_on": ["t-add"]})
            if t.task_id == "t-mul"
            else t
            for t in plan.tasks
        ]
        return plan.model_copy(update={"tasks": tasks})

    fake_suite.software_architect = architect  # type: ignore[method-assign]


def _depend_sub_on_add_and_mul(fake_suite: FakeSuite) -> None:
    original = fake_suite.software_architect

    def architect(*args, **kwargs) -> ArchitecturePlan:
        plan = original(*args, **kwargs)
        tasks = [
            t.model_copy(update={"depends_on": ["t-add", "t-mul"]})
            if t.task_id == "t-sub"
            else t
            for t in plan.tasks
        ]
        return plan.model_copy(update={"tasks": tasks})

    fake_suite.software_architect = architect  # type: ignore[method-assign]


def _disjoint(fake_suite: FakeSuite) -> None:
    fake_suite.disjoint = True
    fake_suite.register_in_registry = False


# ------------------------------------------------------------ plan rules


def _plan(*depends: list[str]) -> ArchitecturePlan:
    ops = ["add", "mul", "sub"][: len(depends)]
    tasks = [
        add_task(f"t-{op}", op, registry=False).model_copy(
            update={"depends_on": deps}
        )
        for op, deps in zip(ops, depends, strict=True)
    ]
    return ArchitecturePlan(
        overview="o", contracts=[contract(op) for op in ops], tasks=tasks
    )


def test_plan_accepts_dependencies_on_earlier_tasks(runtime: Runtime) -> None:
    plan = _plan([], ["t-add"], ["t-add", "t-mul"])
    assert plan_errors(plan, runtime.driver) == []


@pytest.mark.parametrize(
    ("depends", "message"),
    [
        (([], ["t-mul"]), "depends on itself"),
        (([], ["t-nope"]), "unknown task t-nope"),
        ((["t-mul"], []), "listed later"),
    ],
)
def test_plan_rejects_bad_dependencies(
    runtime: Runtime, depends: tuple[list[str], ...], message: str
) -> None:
    errors = plan_errors(_plan(*depends), runtime.driver)
    assert any(message in e for e in errors), errors


def test_plan_requires_contracts_for_new_modules_unless_dependency_creates_them(
    runtime: Runtime,
) -> None:
    plan = ArchitecturePlan(
        overview="o",
        contracts=[],
        tasks=[
            add_task("t-add", "add", registry=False),
            add_task("t-mul", "mul", registry=False),
        ],
    )
    errors = plan_errors(
        plan, runtime.driver, existing_files=["calc/__init__.py"]
    )
    assert any("t-add: new module calc/add.py" in e for e in errors)
    assert any("t-mul: new module calc/mul.py" in e for e in errors)

    # An existing module or a module created by a depends_on task needs no
    # contract on the dependant task.
    valid = ArchitecturePlan(
        overview="o",
        contracts=[contract("add")],
        tasks=[
            add_task("t-add", "add", registry=False),
            add_task("t-mul", "mul", registry=True).model_copy(
                update={
                    "mutates_modules": ["calc/add.py", "calc/registry.py"],
                    "depends_on": ["t-add"],
                }
            ),
        ],
    )
    assert (
        plan_errors(
            valid,
            runtime.driver,
            existing_files=["calc/__init__.py", "calc/registry.py"],
        )
        == []
    )


def test_plan_rejects_invalid_contract_stub_syntax(runtime: Runtime) -> None:
    bad_contract = contract("add").model_copy(
        update={"stub_code": "def add(a: int, b: int) ->\n"}
    )
    plan = ArchitecturePlan(
        overview="o",
        contracts=[bad_contract],
        tasks=[add_task("t-add", "add", registry=False)],
    )
    errors = plan_errors(plan, runtime.driver, existing_files=[])
    assert any("invalid stub_code syntax" in e for e in errors), errors


def test_apply_contract_stubs_dedupes_imports_across_new_module_contracts(
    runtime: Runtime,
) -> None:
    contracts = [
        InterfaceContract(
            module_path="calc/models.py",
            symbol="First",
            stub_code=(
                "from dataclasses import dataclass\n\n"
                "@dataclass(frozen=True)\n"
                "class First:\n"
                "    x: int\n"
            ),
        ),
        InterfaceContract(
            module_path="calc/models.py",
            symbol="Second",
            stub_code=(
                "from dataclasses import dataclass\n\n"
                "@dataclass(frozen=True)\n"
                "class Second:\n"
                "    y: int\n"
            ),
        ),
    ]
    plan = ArchitecturePlan(
        overview="o",
        contracts=contracts,
        tasks=[add_task("t-add", "add", registry=False)],
    )
    state = MasterState(session_id=SESSION, objective="o", plan=plan)
    touched = apply_contract_stubs(runtime, runtime.paths.root, state)
    assert touched == ["calc/models.py", "calc/models.py"]
    content = (runtime.paths.root / "calc/models.py").read_text(
        encoding="utf-8"
    )
    assert content.count("from dataclasses import dataclass") == 1
    assert content.index("from dataclasses import dataclass") < content.index(
        "class First:"
    )
    ns: dict[str, object] = {}
    exec(compile(content, "calc/models.py", "exec"), ns)
    assert "First" in ns and "Second" in ns


def test_plan_rejects_unimported_names_in_contract_stubs(
    runtime: Runtime,
) -> None:
    missing_decorator = InterfaceContract(
        module_path="calc/add.py",
        symbol="Sprint",
        stub_code=(
            "@dataclass(frozen=True)\n"
            "class Sprint:\n"
            "    start_date: date\n"
            "    def __post_init__(self) -> None:\n"
            "        raise NotImplementedError\n"
        ),
    )
    missing_base = InterfaceContract(
        module_path="calc/mul.py",
        symbol="SqliteStore",
        stub_code="class SqliteStore(SprintMixin, StoreBase):\n    pass\n",
    )
    plan = ArchitecturePlan(
        overview="o",
        contracts=[missing_decorator, missing_base],
        tasks=[
            add_task("t-add", "add", registry=False),
            add_task("t-mul", "mul", registry=False),
        ],
    )
    errors = plan_errors(
        plan, runtime.driver, existing_files=[], root=runtime.paths.root
    )
    assert any("undefined name 'dataclass'" in e for e in errors), errors
    assert any("undefined name 'date'" in e for e in errors), errors
    assert any("undefined name 'SprintMixin'" in e for e in errors), errors

    fixed = ArchitecturePlan(
        overview="o",
        contracts=[
            missing_decorator.model_copy(
                update={
                    "stub_code": (
                        "from dataclasses import dataclass\n"
                        "from datetime import date\n\n"
                        + missing_decorator.stub_code
                    )
                }
            ),
            missing_base.model_copy(
                update={
                    "stub_code": (
                        "from calc.sprints import SprintMixin, StoreBase\n\n"
                        + missing_base.stub_code
                    )
                }
            ),
        ],
        tasks=plan.tasks,
    )
    assert (
        plan_errors(
            fixed, runtime.driver, existing_files=[], root=runtime.paths.root
        )
        == []
    )


# ------------------------------------------------------------ scheduling


def test_dependent_task_starts_from_its_dependencys_merged_code(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    _disjoint(fake_suite)
    _depend_mul_on_add(fake_suite)
    seen: dict[str, str] = {}
    original_red = fake_suite.phase_red

    def spying_red(task, contracts, feedback, config, audit=None):
        worktree = Path(config["configurable"]["worktree_path"])
        seen[task.task_id] = (worktree / "calc/add.py").read_text()
        return original_red(task, contracts, feedback, config, audit)

    fake_suite.phase_red = spying_red  # type: ignore[method-assign]
    start_master(graphs, SESSION, "objective")
    _approve(graphs)

    assert _next(graphs) == (GATE_INTEGRATION,)
    assert "NotImplementedError" in seen["t-add"]
    assert "return a + b" in seen["t-mul"]
    order = [c for c in fake_suite.calls if c[0] == "phase_refactor"]
    reds = [c for c in fake_suite.calls if c[0] == "phase_red"]
    assert fake_suite.calls.index(order[0]) < fake_suite.calls.index(reds[1])
    state = _state(graphs)
    assert state.merged == ["t-add", "t-mul"]
    assert {r.status for r in state.tasks.values()} == {TaskStatus.COMPLETED}


def test_failed_dependency_strands_dependants_and_aborts(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    _disjoint(fake_suite)
    _depend_mul_on_add(fake_suite)
    fake_suite.green_failures["t-add"] = 10
    start_master(graphs, SESSION, "objective")
    _approve(graphs)
    assert _next(graphs) == (GATE_BLOCKED_TASKS,)

    (blocked,) = list_blocked_tasks(graphs, saver, SESSION)
    resume_task(graphs, blocked, HumanDecision(action="abort"))
    assert continue_master(graphs, SESSION).next == ()
    final = _state(graphs)
    assert final.phase is MasterPhase.ABORTED and "t-add" in final.error
    assert final.tasks["t-mul"].status is TaskStatus.PENDING
    assert ("phase_red", "t-mul") not in fake_suite.calls


def test_dependency_merge_conflict_can_be_resolved_after_restart(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    fake_suite.ops = ("add", "mul", "sub")
    _depend_sub_on_add_and_mul(fake_suite)
    start_master(graphs, SESSION, "objective")
    _approve(graphs)

    state = _state(graphs)
    record = state.tasks["t-sub"]
    assert _next(graphs) == (GATE_BLOCKED_TASKS,)
    assert record.status is TaskStatus.BLOCKED
    assert record.recovery is RecoveryKind.DEPENDENCY_MERGE
    assert ("phase_red", "t-sub") not in fake_suite.calls

    restarted = Runtime(runtime.paths, runtime.config, fake_suite)  # type: ignore[arg-type]
    resumed_graphs = build_graphs(restarted, saver)
    (blocked,) = list_blocked_tasks(resumed_graphs, saver, SESSION)
    assert blocked.task_id == "t-sub"
    assert blocked.actions == ["resume", "abort"]
    assert "was aborted" in blocked.reason
    assert "`git merge " in blocked.reason

    worktree = Path(record.worktree_path)
    git.run_git(
        worktree, "merge", "--no-ff", state.tasks["t-mul"].branch, check=False
    )
    assert git.merge_in_progress(worktree)
    (worktree / "calc/registry.py").write_text(
        '"""Operation registry."""\n\n\n'
        'def register_add() -> str:\n    return "add"\n\n\n'
        'def register_mul() -> str:\n    return "mul"\n',
        encoding="utf-8",
    )
    git.run_git(worktree, "add", "--", "calc/registry.py")
    git.commit_merge(worktree, "merge dependencies for t-sub")

    resume_task(resumed_graphs, blocked, HumanDecision(action="resume"))
    continue_master(resumed_graphs, SESSION)

    assert ("phase_red", "t-sub") in fake_suite.calls
    assert _state(resumed_graphs).tasks["t-sub"].status is TaskStatus.COMPLETED


def test_merge_branch_aborts_a_conflicting_merge(git_repo: Path) -> None:
    registry = git_repo / "calc/registry.py"
    git.run_git(git_repo, "checkout", "-q", "-b", "dep")
    registry.write_text("DEP = 1\n", encoding="utf-8")
    git.run_git(git_repo, "commit", "-qam", "dep")
    git.run_git(git_repo, "checkout", "-q", "main")
    registry.write_text("MAIN = 1\n", encoding="utf-8")
    git.run_git(git_repo, "commit", "-qam", "main")
    head = git.run_git(git_repo, "rev-parse", "HEAD")

    with pytest.raises(git.GitError):
        git.merge_branch(git_repo, "dep", "merge dep")

    assert not git.merge_in_progress(git_repo)
    assert git.run_git(git_repo, "rev-parse", "HEAD") == head
    assert git.changed_paths(git_repo) == []


# --------------------------------------------------- environment failures


def test_infra_error_stops_dispatch_until_resumed(
    runtime: Runtime,
    saver: SqliteSaver,
    fake_suite: FakeSuite,
    runner_faults: RunnerFaults,
) -> None:
    graphs = build_graphs(runtime, saver)
    runner_faults.infra_on = {1}
    start_master(graphs, SESSION, "objective")
    _approve(graphs)

    assert _next(graphs) == (GATE_BLOCKED_TASKS,)
    state = _state(graphs)
    assert state.tasks["t-add"].recovery is RecoveryKind.INFRA
    assert state.tasks["t-mul"].status is TaskStatus.PENDING
    assert not [c for c in fake_suite.calls if c[1] == "t-mul"]
    assert runtime.halts.reason(SESSION) is not None

    (blocked,) = list_blocked_tasks(graphs, saver, SESSION)
    resume_task(graphs, blocked, HumanDecision(action="resume"))
    assert runtime.halts.reason(SESSION) is None
    continue_master(graphs, SESSION)
    assert _next(graphs) == (GATE_INTEGRATION,)
    assert {r.status for r in _state(graphs).tasks.values()} == {
        TaskStatus.COMPLETED
    }


def test_halted_task_blocks_before_calling_its_agent(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    fake_suite.ops = ("add",)
    runtime.halts.halt(SESSION, "pytest is missing")
    start_master(graphs, SESSION, "objective")
    _approve(graphs)

    state = _state(graphs)
    assert state.tasks["t-add"].recovery is RecoveryKind.HALTED
    assert "pytest is missing" in state.tasks["t-add"].error
    assert not [c for c in fake_suite.calls if c[0] == "phase_red"]
    (blocked,) = list_blocked_tasks(graphs, saver, SESSION)
    assert blocked.actions == ["resume", "abort"]

    runtime.halts.clear(SESSION)
    resume_task(graphs, blocked, HumanDecision(action="resume"))
    continue_master(graphs, SESSION)
    assert _next(graphs) == (GATE_INTEGRATION,)


def test_halted_task_stays_paused_after_runtime_restart(
    runtime: Runtime,
    saver: SqliteSaver,
    fake_suite: FakeSuite,
    runner_faults: RunnerFaults,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graphs = build_graphs(runtime, saver)
    _disjoint(fake_suite)
    runner_faults.infra_on = {1}
    halted = threading.Event()
    original_halt = HaltRegistry.halt

    def signal_halt(
        self, session_id: str, reason: str, task_id: str = ""
    ) -> None:
        original_halt(self, session_id, reason, task_id)
        halted.set()

    monkeypatch.setattr(HaltRegistry, "halt", signal_halt)
    original_red = fake_suite.phase_red

    def red(task, contracts, feedback, config, audit=None):
        if task.task_id == "t-mul":
            assert halted.wait(30)
        return original_red(task, contracts, feedback, config, audit)

    fake_suite.phase_red = red
    start_master(graphs, SESSION, "objective")
    _approve(graphs)

    blocked = list_blocked_tasks(graphs, saver, SESSION)
    assert {task.recovery for task in blocked} == {
        RecoveryKind.INFRA,
        RecoveryKind.HALTED,
    }
    halted_task = next(
        task for task in blocked if task.recovery is RecoveryKind.HALTED
    )

    restarted = Runtime(runtime.paths, runtime.config, fake_suite)  # type: ignore[arg-type]
    resumed_graphs = build_graphs(restarted, saver)
    calls_before = list(fake_suite.calls)
    resume_task(resumed_graphs, halted_task, HumanDecision(action="resume"))

    assert fake_suite.calls == calls_before
    refreshed = list_blocked_tasks(resumed_graphs, saver, SESSION)
    assert (
        next(
            task for task in refreshed if task.task_id == halted_task.task_id
        ).recovery
        is RecoveryKind.HALTED
    )
