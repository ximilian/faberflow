from __future__ import annotations

import os
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest
from langgraph.checkpoint.sqlite import SqliteSaver

from faberflow import git
from faberflow.agents import AgentRun
from faberflow.config import load_config
from faberflow.contracts import apply_contracts, interface_violations
from faberflow.drivers import LANGUAGES
from faberflow.graph import (
    GATE_BLOCKED_TASKS,
    GATE_INTEGRATION,
    GATE_TASK_APPROVAL,
    Runtime,
    build_graphs,
)
from faberflow.graph.runtime import HaltRegistry
from faberflow.paths import PathSecurityError, ProjectPaths
from faberflow.persistence import open_checkpointer
from faberflow.policy import plan_errors
from faberflow.prompts import contract_rules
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
    MasterPhase,
    MasterState,
    ModuleContract,
    RecoveryKind,
    SymbolStub,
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
    config.limits.max_build_retries = 2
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

    def architect(*args, **kwargs) -> AgentRun[ArchitecturePlan]:
        plan = original(*args, **kwargs).output
        tasks = [
            t.model_copy(update={"depends_on": ["t-add"]})
            if t.task_id == "t-mul"
            else t
            for t in plan.tasks
        ]
        return AgentRun(output=plan.model_copy(update={"tasks": tasks}))

    fake_suite.software_architect = architect  # type: ignore[method-assign]


def _depend_sub_on_add_and_mul(fake_suite: FakeSuite) -> None:
    original = fake_suite.software_architect

    def architect(*args, **kwargs) -> AgentRun[ArchitecturePlan]:
        plan = original(*args, **kwargs).output
        tasks = [
            t.model_copy(update={"depends_on": ["t-add", "t-mul"]})
            if t.task_id == "t-sub"
            else t
            for t in plan.tasks
        ]
        return AgentRun(output=plan.model_copy(update={"tasks": tasks}))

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


def _calling_plan(
    *,
    depends: list[str] | None = None,
    prose: str = "Calls calc.add.add to do the work",
    add_code: str | None = None,
) -> ArchitecturePlan:
    """t-mul's description names t-add's function, as the failing plan did."""
    add_contract = contract("add")
    if add_code is not None:
        add_contract = ModuleContract(
            module_path="calc/add.py",
            symbols=[SymbolStub(symbol="add", code=add_code)],
        )
    mul = add_task("t-mul", "mul", registry=False).model_copy(
        update={"description": prose, "depends_on": depends or []}
    )
    return ArchitecturePlan(
        overview="o",
        contracts=[add_contract, contract("mul")],
        tasks=[add_task("t-add", "add", registry=False), mul],
    )


def test_plan_rejects_a_task_that_calls_a_siblings_stub_in_parallel(
    runtime: Runtime,
) -> None:
    errors = plan_errors(_calling_plan(), runtime.driver)

    (error,) = [e for e in errors if "unimplemented stubs" in e]
    assert error.startswith("t-mul: uses add from t-add")
    assert "`depends_on`" in error


def test_plan_accepts_a_task_that_depends_on_the_sibling_it_calls(
    runtime: Runtime,
) -> None:
    plan = _calling_plan(depends=["t-add"])
    assert plan_errors(plan, runtime.driver) == []


def test_plan_accepts_a_sibling_stub_that_is_not_called(
    runtime: Runtime,
) -> None:
    """A constant is real at import time, so naming it needs no ordering."""
    plan = _calling_plan(
        prose="Reads calc.add.add as a plain value",
        add_code="add = 3\n",
    )
    assert plan_errors(plan, runtime.driver) == []


def test_plan_accepts_independent_tasks_that_do_not_name_each_other(
    runtime: Runtime,
) -> None:
    plan = _calling_plan(prose="Implement calc.mul.mul on its own")
    assert plan_errors(plan, runtime.driver) == []


def test_plan_finds_a_call_named_only_in_a_contract_stub(
    runtime: Runtime,
) -> None:
    plan = _calling_plan(prose="Implement calc.mul.mul on its own")
    mul_stub = (
        plan.contracts[1]
        .symbols[0]
        .model_copy(update={"description": "Delegates to add and multiplies"})
    )
    plan.contracts[1].symbols[0] = mul_stub

    errors = plan_errors(plan, runtime.driver)

    assert any(e.startswith("t-mul: uses add from t-add") for e in errors)


def test_plan_asks_only_the_later_task_when_two_tasks_name_each_other(
    runtime: Runtime,
) -> None:
    """Both orderings cannot hold: only the task listed later is told."""
    plan = _calling_plan()
    plan.tasks[0] = plan.tasks[0].model_copy(
        update={"description": "Uses calc.mul.mul too"}
    )

    errors = [e for e in plan_errors(plan, runtime.driver) if "stubs" in e]

    assert [e.split(":")[0] for e in errors] == ["t-mul"]


def test_plan_does_not_ask_for_a_dependency_cycle(runtime: Runtime) -> None:
    plan = _calling_plan()
    plan.tasks[0] = plan.tasks[0].model_copy(
        update={"description": "Uses calc.mul.mul too"}
    )
    plan.tasks[1] = plan.tasks[1].model_copy(update={"depends_on": ["t-add"]})

    assert [e for e in plan_errors(plan, runtime.driver) if "stubs" in e] == []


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


def test_plan_rejects_invalid_contract_stubs(runtime: Runtime) -> None:
    def plan_with(code: str) -> ArchitecturePlan:
        stub = SymbolStub(symbol="add", code=code)
        return ArchitecturePlan(
            overview="o",
            contracts=[
                ModuleContract(module_path="calc/add.py", symbols=[stub])
            ],
            tasks=[add_task("t-add", "add", registry=False)],
        )

    errors = plan_errors(
        plan_with("def add(a: int, b: int) ->\n"),
        runtime.driver,
        existing_files=[],
    )
    assert any("calc/add.py :: add: invalid syntax" in e for e in errors)
    # Regression: one symbol's code carrying a whole module used to be
    # merged into duplicated docstrings and `__all__` lists.
    errors = plan_errors(
        plan_with(
            '"""Doc."""\n\nfrom x import y\n\n__all__ = ["add"]\n\n'
            "def add(a: int, b: int) -> int:\n    raise NotImplementedError\n"
        ),
        runtime.driver,
        existing_files=[],
    )
    assert any("imports belong" in e for e in errors), errors


def test_plan_rejects_contract_for_unowned_or_test_modules(
    runtime: Runtime,
) -> None:
    stub = SymbolStub(symbol="x", code="x = 1")
    plan = ArchitecturePlan(
        overview="o",
        contracts=[
            ModuleContract(module_path="calc/other.py", symbols=[stub]),
            ModuleContract(module_path="tests/test_x.py", symbols=[stub]),
        ],
        tasks=[add_task("t-add", "add", registry=False)],
    )
    errors = plan_errors(plan, runtime.driver)
    assert "contract calc/other.py: not owned by any task" in errors
    assert "contract tests/test_x.py: not a python source module" in errors


def test_plan_rejects_a_schema_shaped_placeholder_plan(
    runtime: Runtime,
) -> None:
    """Regression: a starved architect's stub plan reached the approval gate.

    That plan was schema-valid and ownership-valid, so every earlier rule here
    accepted it; PhaseRed then spent its whole iteration budget searching for
    the literal word and blocked with "no files edited".
    """
    task = add_task("placeholder", "add", registry=False).model_copy(
        update={
            "title": "placeholder",
            "description": "placeholder",
            "mutates_modules": ["calc/__init__.py"],
            "test_files": ["tests/test_placeholder.py"],
            "acceptance_criteria": [],
        }
    )
    plan = ArchitecturePlan(overview="placeholder", contracts=[], tasks=[task])

    errors = plan_errors(
        plan, runtime.driver, existing_files=["calc/__init__.py"]
    )

    assert any(e.startswith("overview is a placeholder") for e in errors)
    assert any("placeholder: title is a placeholder" in e for e in errors)
    assert any("description is a placeholder" in e for e in errors)
    assert any("acceptance_criteria is empty" in e for e in errors)
    assert any("test_placeholder.py names a placeholder" in e for e in errors)


def test_plan_rejects_task_content_that_cannot_be_executed(
    runtime: Runtime,
) -> None:
    task = add_task("t-add", "add", registry=False).model_copy(
        update={"description": "do", "acceptance_criteria": ["todo"]}
    )
    plan = ArchitecturePlan(
        overview="o", contracts=[contract("add")], tasks=[task]
    )
    errors = plan_errors(plan, runtime.driver, existing_files=[])
    assert any("too short to execute" in e for e in errors), errors
    assert any("acceptance_criteria are placeholders" in e for e in errors), (
        errors
    )
    # A concise but real description must survive: a false rejection costs one
    # of only three planning attempts.
    terse = task.model_copy(
        update={"description": "Implement calc.add.", "acceptance_criteria": []}
    )
    errors = plan_errors(
        ArchitecturePlan(
            overview="o", contracts=[contract("add")], tasks=[terse]
        ),
        runtime.driver,
        existing_files=[],
    )
    assert not any("too short" in e for e in errors), errors


def test_plan_accepts_actionable_task_content(runtime: Runtime) -> None:
    """The content rules must not reject a plan the architect can act on."""
    plan = ArchitecturePlan(
        overview="One task per operation, each owning its module.",
        contracts=[contract("add")],
        tasks=[add_task("t-add", "add", registry=False)],
    )
    assert plan_errors(plan, runtime.driver, existing_files=[]) == []


def _facade_plan(*facade_deps: str, add_deps: tuple[str, ...] = ()):
    tasks = [
        add_task("t-add", "add", registry=False).model_copy(
            update={"depends_on": list(add_deps)}
        ),
        add_task("t-mul", "mul", registry=False),
        add_task("t-api", "api", registry=False).model_copy(
            update={
                "mutates_modules": ["calc/__init__.py"],
                "depends_on": list(facade_deps),
            }
        ),
    ]
    return ArchitecturePlan(
        overview="o", contracts=[contract("add"), contract("mul")], tasks=tasks
    )


def test_plan_requires_a_facade_to_depend_on_its_package_writers(
    runtime: Runtime,
) -> None:
    """Regression: a parallel facade task blocked on its siblings' stubs."""
    errors = plan_errors(_facade_plan(), runtime.driver)
    assert any(
        "t-api: re-exports package calc but does not depend on t-add, t-mul"
        in e
        for e in errors
    ), errors

    assert plan_errors(_facade_plan("t-add", "t-mul"), runtime.driver) == []


def test_plan_accepts_a_facade_reaching_writers_transitively(
    runtime: Runtime,
) -> None:
    plan = _facade_plan("t-mul")
    tasks = [
        t.model_copy(update={"depends_on": ["t-add"]})
        if t.task_id == "t-mul"
        else t
        for t in plan.tasks
    ]
    plan = plan.model_copy(update={"tasks": tasks})
    assert plan_errors(plan, runtime.driver) == []


def test_plan_facade_rule_never_demands_a_cycle(runtime: Runtime) -> None:
    facade = add_task("t-api", "api", registry=False).model_copy(
        update={"mutates_modules": ["calc/__init__.py"]}
    )
    builds_on_facade = add_task("t-add", "add", registry=False).model_copy(
        update={"depends_on": ["t-api"]}
    )
    plan = ArchitecturePlan(
        overview="o",
        contracts=[contract("add")],
        tasks=[facade, builds_on_facade],
    )
    assert plan_errors(plan, runtime.driver) == []


MODELS = ModuleContract(
    module_path="calc/models.py",
    doc="Calculator records.",
    imports=[
        "from dataclasses import dataclass",
        "from pathlib import Path",
        "from dataclasses import field",
    ],
    exports=["First", "Second"],
    symbols=[
        SymbolStub(
            symbol="First.save",
            code="def save(self, target: Path) -> None:\n"
            "    raise NotImplementedError\n",
        ),
        SymbolStub(
            symbol="First",
            code="@dataclass(frozen=True)\nclass First:\n    x: int\n",
        ),
        SymbolStub(
            symbol="Second",
            code="@dataclass\nclass Second:\n"
            "    ys: list[int] = field(default_factory=list)\n",
        ),
    ],
)


def test_apply_contracts_builds_one_module_in_a_fixed_layout(
    runtime: Runtime,
) -> None:
    root = runtime.paths.root
    assert contract_errors_for(runtime, MODELS) == []
    assert apply_contracts(runtime.driver, root, [MODELS]) == ["calc/models.py"]
    content = (root / "calc/models.py").read_text(encoding="utf-8")
    assert content.startswith('"""Calculator records."""')
    assert content.count("Calculator records.") == 1
    assert content.count("__all__") == 1
    assert content.count("import dataclass") == 1
    assert (
        content.index("from pathlib import Path")
        < content.index("__all__")
        < content.index("class First:")
        < content.index("def save")
        < content.index("class Second:")
    )
    ns: dict[str, object] = {}
    exec(compile(content, "calc/models.py", "exec"), ns)
    assert ns["__doc__"] == "Calculator records."
    assert ns["__all__"] == ["First", "Second"]
    # Replays converge: nothing left to stub.
    assert apply_contracts(runtime.driver, root, [MODELS]) == []


def test_apply_contracts_extends_existing_modules_without_overwriting(
    runtime: Runtime,
) -> None:
    root = runtime.paths.root
    registry = root / "calc/registry.py"
    registry.write_text(
        '"""Operation registry."""\n\nOPS = {}\n\n\n'
        "class Registry:\n    def get(self):\n        return 1\n"
    )
    contract = ModuleContract(
        module_path="calc/registry.py",
        doc="Ignored for existing files.",
        imports=["from collections.abc import Callable"],
        symbols=[
            SymbolStub(
                symbol="Registry.get",
                code="def get(self):\n    raise NotImplementedError\n",
            ),
            SymbolStub(
                symbol="Registry.add",
                code="def add(self, op: Callable[[int, int], int]) -> None:\n"
                "    raise NotImplementedError\n",
            ),
        ],
    )
    assert apply_contracts(runtime.driver, root, [contract]) == [
        "calc/registry.py"
    ]
    content = registry.read_text(encoding="utf-8")
    assert "Ignored" not in content
    assert "return 1" in content
    assert content.index("def get") < content.index("def add")
    assert content.index("Callable") < content.index("OPS = {}")


@pytest.mark.parametrize("kind", ["protected-dir", "file-symlink", "hardlink"])
def test_contract_paths_reject_aliases(runtime: Runtime, kind: str) -> None:
    root = runtime.paths.root
    (root / ".faberflow").mkdir(exist_ok=True)
    target = (
        root / ".faberflow" / "settings.py"
        if kind == "protected-dir"
        else root / "calc" / "target.py"
    )
    target.write_text("SETTING = 1\n")
    if kind == "protected-dir":
        (root / "public").symlink_to(
            root / ".faberflow", target_is_directory=True
        )
        module = "public/settings.py"
    elif kind == "file-symlink":
        (root / "calc" / "alias.py").symlink_to(target)
        module = "calc/alias.py"
    else:
        os.link(target, root / "calc" / "linked.py")
        module = "calc/linked.py"
    stub = ModuleContract(
        module_path=module,
        symbols=[
            SymbolStub(
                symbol="added",
                code="def added():\n    raise NotImplementedError\n",
            )
        ],
    )
    errors = contract_errors_for(runtime, stub)
    assert any(
        f"contract {module}: cannot build the module" in e for e in errors
    ), errors
    with pytest.raises(PathSecurityError):
        apply_contracts(runtime.driver, root, [stub])
    assert target.read_text() == "SETTING = 1\n"


def contract_errors_for(
    runtime: Runtime, *contracts: ModuleContract
) -> list[str]:
    owner = add_task("t-add", "add", registry=False).model_copy(
        update={"mutates_modules": [c.module_path for c in contracts]}
    )
    plan = ArchitecturePlan(
        overview="o", contracts=list(contracts), tasks=[owner]
    )
    return plan_errors(
        plan, runtime.driver, existing_files=[], root=runtime.paths.root
    )


def test_plan_rejects_unimported_names_and_undefined_exports(
    runtime: Runtime,
) -> None:
    sprint = ModuleContract(
        module_path="calc/add.py",
        exports=["Sprint", "Missing"],
        symbols=[
            SymbolStub(
                symbol="Sprint",
                code="@dataclass(frozen=True)\nclass Sprint(StoreBase):\n"
                "    start_date: date\n",
            )
        ],
    )
    errors = contract_errors_for(runtime, sprint)
    assert any("undefined name 'dataclass'" in e for e in errors), errors
    assert any("undefined name 'date'" in e for e in errors), errors
    assert any("undefined name 'StoreBase'" in e for e in errors), errors
    assert any("export 'Missing' is not defined" in e for e in errors)

    fixed = sprint.model_copy(
        update={
            "exports": ["Sprint"],
            "imports": [
                "from dataclasses import dataclass",
                "from datetime import date",
                "from calc.base import StoreBase",
            ],
        }
    )
    assert contract_errors_for(runtime, fixed) == []


def test_plan_rejects_methods_of_unknown_classes(runtime: Runtime) -> None:
    orphan = ModuleContract(
        module_path="calc/add.py",
        symbols=[
            SymbolStub(
                symbol="Nope.run",
                code="def run(self):\n    raise NotImplementedError\n",
            )
        ],
    )
    errors = contract_errors_for(runtime, orphan)
    assert any("class 'Nope' not found" in e for e in errors), errors


def test_package_facade_may_export_reexported_names(runtime: Runtime) -> None:
    facade = ModuleContract(
        module_path="calc/facade.py",
        imports=["from calc.registry import REGISTRY"],
        exports=["REGISTRY", "lookup"],
        symbols=[
            SymbolStub(
                symbol="lookup",
                code="def lookup(name: str) -> int:\n"
                "    raise NotImplementedError\n",
            )
        ],
    )
    assert contract_errors_for(runtime, facade) == []


def test_import_only_facade_is_assembled_and_idempotent(
    runtime: Runtime,
) -> None:
    root = runtime.paths.root
    facade = ModuleContract(
        module_path="calc/facade.py",
        doc="Public API.",
        imports=["from calc.registry import REGISTRY"],
        exports=["REGISTRY"],
    )
    assert contract_errors_for(runtime, facade) == []
    assert apply_contracts(runtime.driver, root, [facade]) == ["calc/facade.py"]
    content = (root / "calc/facade.py").read_text(encoding="utf-8")
    assert content.startswith('"""Public API."""')
    assert '__all__ = ["REGISTRY"]' in content
    assert apply_contracts(runtime.driver, root, [facade]) == []


def test_every_language_has_contract_rules() -> None:
    for language in LANGUAGES:
        assert contract_rules(language).startswith("# Contract rules")


def test_interface_violations_guard_contracts_and_public_api(
    runtime: Runtime,
) -> None:
    root = runtime.paths.root
    module = root / "calc" / "add.py"
    module.write_text(
        "def add(a: int, b: int) -> int:\n    raise NotImplementedError\n\n\n"
        "def helper() -> int:\n    return 1\n\n\n"
        "def _private() -> int:\n    return 2\n"
    )
    git.run_git(root, "add", "-A")
    git.run_git(root, "commit", "-q", "-m", "stub add")
    base = git.head_commit(root)

    def violations() -> list[str]:
        return interface_violations(
            runtime.driver, root, ["calc/add.py"], [contract("add")], base
        )

    # Implementing bodies and dropping private helpers is fine.
    module.write_text(
        "def add(a: int, b: int) -> int:\n    return a + b\n\n\n"
        "def helper() -> int:\n    return 3\n"
    )
    assert violations() == []
    module.write_text("def add(a: int, b: int, c: int = 0) -> int:\n    ...\n")
    errors = violations()
    assert any("contract `add` changed" in e for e in errors), errors
    assert "calc/add.py: `helper` was removed" in errors
    module.unlink()
    assert violations() == ["calc/add.py: the module was deleted"]


# ------------------------------------------------------------ scheduling


def test_dependent_task_starts_from_its_dependencys_merged_code(
    runtime: Runtime,
    saver: SqliteSaver,
    fake_suite: FakeSuite,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graphs = build_graphs(runtime, saver)
    _disjoint(fake_suite)
    _depend_mul_on_add(fake_suite)
    seen: dict[str, str] = {}
    original_builder = fake_suite.builder
    merge_dependency = git.merge_branch

    def advance_branch_before_merge(*args, **kwargs):
        upstream = runtime.paths.task_worktree(SESSION, "t-add")
        (upstream / "late.txt").write_text("not in the accepted commit\n")
        git.commit_all(upstream, "late change")
        return merge_dependency(*args, **kwargs)

    monkeypatch.setattr(git, "merge_branch", advance_branch_before_merge)

    def spying_builder(task, contracts, plan, feedback, config, audit=None):
        worktree = Path(config["configurable"]["worktree_path"])
        assert not (worktree / "late.txt").exists()
        seen[task.task_id] = (worktree / "calc/add.py").read_text()
        return original_builder(task, contracts, plan, feedback, config, audit)

    fake_suite.builder = spying_builder  # type: ignore[method-assign]
    start_master(graphs, SESSION, "objective")
    _approve(graphs)

    assert _next(graphs) == (GATE_INTEGRATION,)
    assert "NotImplementedError" in seen["t-add"]
    assert "return a + b" in seen["t-mul"]
    # t-mul only starts once t-add was built, verified and reviewed.
    reviewed = fake_suite.calls.index(("task_review", "t-add"))
    builds = [c for c in fake_suite.calls if c[0] == "builder"]
    assert reviewed < fake_suite.calls.index(builds[1])
    state = _state(graphs)
    assert state.merged == ["t-add", "t-mul"]
    assert not (Path(state.integration_path) / "late.txt").exists()
    assert {r.status for r in state.tasks.values()} == {TaskStatus.COMPLETED}


def test_failed_dependency_strands_dependants_and_aborts(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    _disjoint(fake_suite)
    _depend_mul_on_add(fake_suite)
    fake_suite.build_failures["t-add"] = 10
    start_master(graphs, SESSION, "objective")
    _approve(graphs)
    assert _next(graphs) == (GATE_BLOCKED_TASKS,)

    (blocked,) = list_blocked_tasks(graphs, saver, SESSION)
    resume_task(graphs, blocked, HumanDecision(action="abort"))
    assert continue_master(graphs, SESSION).next == ()
    final = _state(graphs)
    assert final.phase is MasterPhase.ABORTED and "t-add" in final.error
    assert final.tasks["t-mul"].status is TaskStatus.PENDING
    assert ("builder", "t-mul") not in fake_suite.calls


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
    assert ("builder", "t-sub") not in fake_suite.calls

    restarted = Runtime(runtime.paths, runtime.config, fake_suite)  # type: ignore[arg-type]
    resumed_graphs = build_graphs(restarted, saver)
    (blocked,) = list_blocked_tasks(resumed_graphs, saver, SESSION)
    assert blocked.task_id == "t-sub"
    assert blocked.actions == ["resume", "abort"]
    assert "was aborted" in blocked.reason
    assert "`git merge " in blocked.reason

    worktree = Path(record.worktree_path)
    git.run_git(
        worktree,
        "merge",
        "--no-ff",
        state.tasks["t-mul"].accepted_commit,
        check=False,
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

    assert ("builder", "t-sub") in fake_suite.calls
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


def test_merge_branch_auto_resolves_conflicts_outside_owned_paths(
    git_repo: Path,
) -> None:
    """A conflict in a file the merging task does not own takes `branch`."""
    registry = git_repo / "calc/registry.py"
    git.run_git(git_repo, "checkout", "-q", "-b", "dep")
    registry.write_text("DEP = 1\n", encoding="utf-8")
    git.run_git(git_repo, "commit", "-qam", "dep")
    git.run_git(git_repo, "checkout", "-q", "main")
    registry.write_text("MAIN = 1\n", encoding="utf-8")
    git.run_git(git_repo, "commit", "-qam", "main")

    merged = git.merge_branch(
        git_repo, "dep", "merge dep", owned_paths=["calc/other.py"]
    )

    assert merged is True
    assert not git.merge_in_progress(git_repo)
    assert git.changed_paths(git_repo) == []
    assert registry.read_text(encoding="utf-8") == "DEP = 1\n"


def test_merge_branch_aborts_instead_of_committing_a_mis_resolved_conflict(
    git_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If auto-resolution lands on content other than `branch`'s, abort.

    Regression test: a prior bug let `checkout --theirs` resolution be
    committed even when, for any reason (a bad git state, a hook, an
    interrupted checkout), the staged content ended up not matching the
    dependency branch's own blob -- silently regressing an unowned file back
    to stale/stub content instead of genuinely taking `branch`'s side.
    """
    registry = git_repo / "calc/registry.py"
    git.run_git(git_repo, "checkout", "-q", "-b", "dep")
    registry.write_text("DEP = 1\n", encoding="utf-8")
    git.run_git(git_repo, "commit", "-qam", "dep")
    git.run_git(git_repo, "checkout", "-q", "main")
    registry.write_text("MAIN = 1\n", encoding="utf-8")
    git.run_git(git_repo, "commit", "-qam", "main")
    head = git.run_git(git_repo, "rev-parse", "HEAD")

    real_checkout_theirs_done = False

    real_run_git = git.run_git

    def fake_run_git(cwd: Path, *args: str, **kwargs: object) -> str:
        nonlocal real_checkout_theirs_done
        if (
            args[:2] == ("checkout", "--theirs")
            and not real_checkout_theirs_done
        ):
            real_checkout_theirs_done = True
            # Simulate a resolution that lands on neither side cleanly.
            registry.write_text("WRONG = 1\n", encoding="utf-8")
            return ""
        return real_run_git(cwd, *args, **kwargs)

    monkeypatch.setattr(git, "run_git", fake_run_git)

    with pytest.raises(git.GitError, match="did not match"):
        git.merge_branch(
            git_repo, "dep", "merge dep", owned_paths=["calc/other.py"]
        )

    monkeypatch.undo()
    assert not git.merge_in_progress(git_repo)
    assert git.run_git(git_repo, "rev-parse", "HEAD") == head
    assert git.changed_paths(git_repo) == []


def test_merge_branch_still_aborts_conflicts_inside_owned_paths(
    git_repo: Path,
) -> None:
    """A conflict in a file the merging task owns is still left for a human."""
    registry = git_repo / "calc/registry.py"
    git.run_git(git_repo, "checkout", "-q", "-b", "dep")
    registry.write_text("DEP = 1\n", encoding="utf-8")
    git.run_git(git_repo, "commit", "-qam", "dep")
    git.run_git(git_repo, "checkout", "-q", "main")
    registry.write_text("MAIN = 1\n", encoding="utf-8")
    git.run_git(git_repo, "commit", "-qam", "main")
    head = git.run_git(git_repo, "rev-parse", "HEAD")

    with pytest.raises(git.GitError):
        git.merge_branch(
            git_repo, "dep", "merge dep", owned_paths=["calc/registry.py"]
        )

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
    # Run 1 must be the verification run, not the builder's own `run_tests`.
    fake_suite.run_tests = False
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


def test_an_environment_roadblock_stops_dispatch_of_dependants(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    """A broken repository would fail every later build the same way."""
    graphs = build_graphs(runtime, saver)
    _disjoint(fake_suite)
    _depend_mul_on_add(fake_suite)
    fake_suite.roadblocks["t-add"] = (
        "environment",
        "tests/conftest.py imports a module that no longer exists",
    )
    start_master(graphs, SESSION, "objective")
    _approve(graphs)

    assert _next(graphs) == (GATE_BLOCKED_TASKS,)
    state = _state(graphs)
    assert state.tasks["t-add"].recovery is RecoveryKind.ENVIRONMENT_ROADBLOCK
    assert "conftest.py imports" in state.tasks["t-add"].error
    assert state.tasks["t-mul"].status is TaskStatus.PENDING
    assert ("builder", "t-mul") not in fake_suite.calls

    (blocked,) = list_blocked_tasks(graphs, saver, SESSION)
    assert blocked.recovery is RecoveryKind.ENVIRONMENT_ROADBLOCK
    assert blocked.actions == [
        "resume",
        "retry",
        "replan",
        "sync-base",
        "abort",
    ]
    resume_task(graphs, blocked, HumanDecision(action="resume"))
    continue_master(graphs, SESSION)

    assert _next(graphs) == (GATE_INTEGRATION,)
    assert {r.status for r in _state(graphs).tasks.values()} == {
        TaskStatus.COMPLETED
    }


def test_finished_work_is_merged_while_another_task_is_environment_blocked(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    """Regression: a blocked task froze the merge of the work it waits for.

    Its tests reach a sibling's code that only exists once that sibling is
    merged, so holding the merge back left both tasks stuck for good.
    """
    graphs = build_graphs(runtime, saver)
    _disjoint(fake_suite)
    fake_suite.roadblocks["t-mul"] = (
        "environment",
        "tests end in NotImplementedError in a sibling's module",
    )
    start_master(graphs, SESSION, "objective")
    _approve(graphs)

    state = _state(graphs)
    assert state.tasks["t-add"].status is TaskStatus.COMPLETED
    assert state.tasks["t-mul"].recovery is RecoveryKind.ENVIRONMENT_ROADBLOCK
    assert state.merged == ["t-add"]
    assert _next(graphs) == (GATE_BLOCKED_TASKS,)


def test_the_session_does_not_finish_while_a_task_is_environment_blocked(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    _disjoint(fake_suite)
    fake_suite.roadblocks["t-mul"] = ("environment", "tests cannot run")
    start_master(graphs, SESSION, "objective")
    _approve(graphs)

    assert _next(graphs) == (GATE_BLOCKED_TASKS,)
    assert _state(graphs).phase is not MasterPhase.DOCUMENTING
    assert ("technical_writer", "") not in fake_suite.calls


def test_the_blocked_task_merges_once_resumed_after_its_sibling(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    _disjoint(fake_suite)
    fake_suite.roadblocks["t-mul"] = ("environment", "tests cannot run")
    start_master(graphs, SESSION, "objective")
    _approve(graphs)
    assert _state(graphs).merged == ["t-add"]

    (blocked,) = list_blocked_tasks(graphs, saver, SESSION)
    resume_task(graphs, blocked, HumanDecision(action="resume"))
    continue_master(graphs, SESSION)

    assert _next(graphs) == (GATE_INTEGRATION,)
    state = _state(graphs)
    assert sorted(state.merged) == ["t-add", "t-mul"]
    assert {r.status for r in state.tasks.values()} == {TaskStatus.COMPLETED}
    assert ("technical_writer", "") in fake_suite.calls


def test_a_plan_roadblock_does_not_stop_independent_work(
    runtime: Runtime, saver: SqliteSaver, fake_suite: FakeSuite
) -> None:
    graphs = build_graphs(runtime, saver)
    _disjoint(fake_suite)
    fake_suite.roadblocks["t-add"] = ("plan", "AC1 contradicts its test case")
    start_master(graphs, SESSION, "objective")
    _approve(graphs)

    state = _state(graphs)
    assert state.tasks["t-add"].recovery is RecoveryKind.PLAN_ROADBLOCK
    assert state.tasks["t-mul"].status is TaskStatus.COMPLETED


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
    assert not [c for c in fake_suite.calls if c[0] == "builder"]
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
    fake_suite.run_tests = False
    runner_faults.infra_on = {1}
    halted = threading.Event()
    original_halt = HaltRegistry.halt

    def signal_halt(
        self, session_id: str, reason: str, task_id: str = ""
    ) -> None:
        original_halt(self, session_id, reason, task_id)
        halted.set()

    monkeypatch.setattr(HaltRegistry, "halt", signal_halt)
    original_builder = fake_suite.builder

    def build(task, contracts, plan, feedback, config, audit=None):
        if task.task_id == "t-mul":
            assert halted.wait(30)
        return original_builder(task, contracts, plan, feedback, config, audit)

    fake_suite.builder = build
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
