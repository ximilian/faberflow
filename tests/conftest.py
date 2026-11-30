from __future__ import annotations

import shlex
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import pytest
import yaml
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, ConfigDict

from faberflow.agents import AgentRun, StructuredOutputError
from faberflow.config import default_config, dump_config
from faberflow.harness import TestRunner
from faberflow.paths import ProjectPaths
from faberflow.policy import AccessPolicy
from faberflow.scaffold import scaffold
from faberflow.state import (
    ArchitecturePlan,
    ModuleContract,
    ProjectContext,
    Requirements,
    RunOutcome,
    SymbolStub,
    TaskReviewVerdict,
    TechnicalTask,
    TestCase,
    TestOutcome,
    TestPlan,
    TestPlanSet,
    TestResult,
)
from faberflow.tools import ALL_TOOLS

PYTEST_COMMAND = f"{shlex.quote(sys.executable)} -m pytest -q -p no:cacheprovider {{targets}}"


def git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout


@pytest.fixture(autouse=True)
def _allow_state_anywhere(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("FABERFLOW_ALLOW_SHARED_STATE", "1")
    monkeypatch.setenv("XDG_CACHE_HOME", str(Path.home() / ".cache"))


@pytest.fixture
def git_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "proj"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    git(repo, "config", "user.name", "Test")
    git(repo, "config", "user.email", "test@example.com")
    (repo / "calc").mkdir()
    (repo / "calc" / "__init__.py").write_text('"""Calculator package."""\n')
    (repo / "calc" / "registry.py").write_text('"""Operation registry."""\n')
    (repo / "tests").mkdir()
    (repo / "tests" / "__init__.py").write_text("")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "initial")
    return repo


@pytest.fixture
def project(git_repo: Path) -> ProjectPaths:
    paths = ProjectPaths(git_repo)
    scaffold(paths, "python")
    config = default_config("python", "proj")
    config.language.test_command = PYTEST_COMMAND
    paths.config_file.write_text(dump_config(config))
    git(git_repo, "add", "-A")
    git(git_repo, "commit", "-q", "-m", "faberflow init")
    return paths


def invoke_tool(name: str, config: RunnableConfig, **args: object) -> str:
    return str(ALL_TOOLS[name].invoke(args, config=config))


def report(
    summary: str = "ok",
    files_edited: list[str] | None = None,
) -> AgentRun:
    return AgentRun(summary=summary, files_edited=files_edited or [])


class AgentReport(BaseModel):
    """Structured schema for runner/engine tests; coding agents return none."""

    model_config = ConfigDict(extra="forbid")

    summary: str
    files_touched: list[str] = []


def add_task(task_id: str, op: str, *, registry: bool = True) -> TechnicalTask:
    # By default every op also registers itself, so tasks share (and
    # serialise on) the registry and integration exercises the structural merge.
    return TechnicalTask(
        task_id=task_id,
        title=f"Implement {op}",
        description=f"Implement calc.{op}.{op}",
        mutates_modules=[
            f"calc/{op}.py",
            *(["calc/registry.py"] if registry else []),
        ],
        test_files=[f"tests/test_{op}.py"],
        acceptance_criteria=[f"{op} works"],
        signatures=[f"def {op}(a: int, b: int) -> int"],
    )


def contract(op: str) -> ModuleContract:
    return ModuleContract(
        module_path=f"calc/{op}.py",
        symbols=[
            SymbolStub(
                symbol=op,
                code=(
                    f"def {op}(a: int, b: int) -> int:\n"
                    "    raise NotImplementedError\n"
                ),
                description=f"{op} two ints",
            )
        ],
    )


IMPLEMENTATIONS = {
    "add": "a + b",
    "mul": "a * b",
    "sub": "a - b",
    "pow": "a**b",
}
EXPECTED = {"add": "5", "mul": "6", "sub": "-1", "pow": "8"}


def case_id(op: str) -> str:
    return f"T1-{op}"


def plan_for(task: TechnicalTask) -> TestPlan:
    op = task.task_id.removeprefix("t-")
    return TestPlan(
        task_id=task.task_id,
        cases=[
            TestCase(
                case_id=case_id(op),
                criterion="AC1",
                given="two ints 2 and 3",
                when=f"calling {op}",
                then="the result is returned",
                expected=EXPECTED.get(op, ""),
            )
        ],
    )


def case_test(op: str, body: str | None = None) -> str:
    """The fake builder's test, tagged with its planned case."""
    body = body or f"assert {op}(2, 3) == {EXPECTED[op]}"
    return (
        f"import pytest\n\nfrom calc.{op} import {op}\n\n\n"
        f'@pytest.mark.case("{case_id(op)}")\n'
        f"def test_{op}():\n    {body}\n"
    )


class FakeSuite:
    """Deterministic agents that act through the real worktree-scoped tools."""

    def __init__(
        self, ops: tuple[str, ...] = ("add", "mul"), *, disjoint: bool = False
    ) -> None:
        self.ops = ops
        self.disjoint = disjoint
        self.calls: list[tuple[str, str]] = []
        self.previous_plans: list[ArchitecturePlan | None] = []
        self.offline_inspected: list[str] = []
        # task_id -> "valid" | "passing" (asserts nothing) | "untagged"
        self.test_mode: dict[str, str] = {}
        # task_id -> builds whose implementation is wrong before it is right
        self.build_failures: dict[str, int] = {}
        # task_id -> builds that leave a module that no longer parses
        self.break_syntax: dict[str, int] = {}
        self.register_in_registry = not disjoint
        # Scripted reviewer answers, consumed in order (default: approve).
        self.review_verdicts: list[bool] = []
        # task_id -> (kind, details) the builder reports instead of building.
        self.roadblocks: dict[str, tuple[str, str]] = {}
        # Feedback each builder run received, as (task_id, feedback).
        self.feedbacks: list[tuple[str, str]] = []
        self.review_briefs: list[str] = []
        self.test_reports: list[str] = []
        self.run_tests = True

    def business_analyst(
        self, objective: str, context: ProjectContext, audit=None
    ) -> Requirements:
        self.calls.append(("business_analyst", ""))
        return Requirements(summary=objective, acceptance_criteria=["ops work"])

    def software_architect(
        self,
        objective,
        context,
        requirements,
        feedback,
        config,
        audit=None,
        previous_plan=None,
    ) -> AgentRun[ArchitecturePlan]:
        self.calls.append(("software_architect", feedback))
        self.previous_plans.append(previous_plan)
        return AgentRun(
            output=ArchitecturePlan(
                overview="Split into one task per operation.",
                contracts=[contract(op) for op in self.ops],
                tasks=[
                    add_task(f"t-{op}", op, registry=not self.disjoint)
                    for op in self.ops
                ],
            )
        )

    def software_architect_offline(
        self,
        objective,
        context,
        requirements,
        feedback,
        inspected,
        config,
        audit=None,
        previous_plan=None,
    ) -> AgentRun[ArchitecturePlan]:
        self.calls.append(("software_architect_offline", feedback))
        self.offline_inspected.append(inspected)
        # The class method: scripted architects replace the instance attribute.
        return FakeSuite.software_architect(
            self,
            objective,
            context,
            requirements,
            feedback,
            config,
            audit,
            previous_plan=previous_plan,
        )

    def test_planner(
        self, objective, requirements, plan, feedback, config, audit=None
    ) -> AgentRun[TestPlanSet]:
        self.calls.append(("test_planner", feedback))
        return AgentRun(
            output=TestPlanSet(plans=[plan_for(t) for t in plan.tasks])
        )

    def builder(self, task, contracts, test_plan, feedback, config, audit=None):
        """Tests first, then the implementation, as one run."""
        self.calls.append(("builder", task.task_id))
        self.feedbacks.append((task.task_id, feedback))
        op = task.task_id.removeprefix("t-")
        worktree = Path(config["configurable"]["worktree_path"])
        roadblock = self.roadblocks.pop(task.task_id, None)
        if roadblock is not None:
            invoke_tool(
                "report_roadblock",
                config,
                kind=roadblock[0],
                details=roadblock[1],
                attempts="read the fixture, tried a local override",
            )
            return report("blocked by something outside my files")
        mode = self.test_mode.get(task.task_id, "valid")
        if mode == "untagged":
            content = (
                f"from calc.{op} import {op}\n\n\ndef test_{op}():\n"
                f"    assert {op}(2, 3) == {EXPECTED[op]}\n"
            )
        else:
            content = case_test(
                op, "assert True" if mode == "passing" else None
            )
        invoke_tool(
            "write_whole_file",
            config,
            filepath=task.test_files[0],
            content=content,
        )
        invoke_tool(
            "update_scratchpad",
            config,
            section="progress",
            content=f"batch 1: tests for {op} written",
        )
        if audit:
            audit("tool_call", {"tool": "write_whole_file"})
        if self.break_syntax.get(task.task_id, 0) > 0:
            self.break_syntax[task.task_id] -= 1
            (worktree / f"calc/{op}.py").write_text(
                f"def {op}(a, b) -> int:\n    return (a\n"
            )
            return report("broke syntax", [task.test_files[0], f"calc/{op}.py"])
        if self.build_failures.get(task.task_id, 0) > 0:
            self.build_failures[task.task_id] -= 1
            impl = "0"
        else:
            impl = IMPLEMENTATIONS[op]
        implementation = (
            f"def {op}(a: int, b: int) -> int:\n    return {impl}\n"
        )
        if "does not parse" in feedback:
            # The AST tools cannot read a broken module: rewrite it whole.
            invoke_tool(
                "write_whole_file",
                config,
                filepath=f"calc/{op}.py",
                content=implementation,
            )
        else:
            invoke_tool(
                "replace_ast_node",
                config,
                filepath=f"calc/{op}.py",
                target_identifier=op,
                new_code=implementation,
            )
        edited = [task.test_files[0], f"calc/{op}.py"]
        if self.register_in_registry and impl != "0":
            registry = (worktree / "calc/registry.py").read_text()
            if f"def register_{op}" not in registry:
                invoke_tool(
                    "insert_ast_node",
                    config,
                    filepath="calc/registry.py",
                    new_code=f'def register_{op}() -> str:\n    return "{op}"\n',
                )
                edited.append("calc/registry.py")
        if self.run_tests:
            self.test_reports.append(invoke_tool("run_tests", config))
        return report("implemented", edited)

    def reconciliation(self, tasks, test_output, config, audit=None):
        self.calls.append(
            ("reconciliation", ",".join(t.task_id for t in tasks))
        )
        return report("reconciled")

    def technical_writer(self, plan, requirements, config, audit=None):
        self.calls.append(("technical_writer", ""))
        invoke_tool(
            "write_whole_file",
            config,
            filepath="docs/architecture.md",
            content="# Architecture\n\n```mermaid\nflowchart LR\n  add --> registry\n  mul --> registry\n```\n",
        )
        return report("docs updated")

    def task_review(
        self, task, test_plan, evidence_brief, config, audit=None
    ) -> AgentRun[TaskReviewVerdict]:
        self.calls.append(("task_review", task.task_id))
        self.review_briefs.append(evidence_brief)
        approved = self.review_verdicts.pop(0) if self.review_verdicts else True
        return AgentRun(
            output=TaskReviewVerdict(
                approved=approved,
                summary="scripted task review",
                reasons=[] if approved else ["weakens the case"],
            )
        )


@pytest.fixture
def fake_suite() -> FakeSuite:
    return FakeSuite()


def script_architect(fake_suite: FakeSuite, modes: list[str]) -> None:
    """Each architect call pops a mode: `schema`, `ownership`, `exhausted`
    (ownership-invalid after the tool budget ran out), `exhausted-valid` or
    valid."""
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
        run = original(
            objective,
            context,
            requirements,
            feedback,
            config,
            audit,
            previous_plan,
        )
        plan = run.output
        assert plan is not None
        mode = modes.pop(0) if modes else "valid"
        if mode == "schema":
            raise StructuredOutputError(
                "ArchitecturePlan", ["tasks: List should have at least 1 item"]
            )
        if mode == "exhausted-valid":
            return AgentRun(output=plan, outcome=RunOutcome.EXHAUSTED)
        if mode in ("ownership", "exhausted"):
            bad = plan.tasks[0].model_copy(
                update={"mutates_modules": ["pyproject.toml"]}
            )
            return AgentRun(
                output=plan.model_copy(
                    update={"tasks": [bad, *plan.tasks[1:]]}
                ),
                outcome=(
                    RunOutcome.EXHAUSTED
                    if mode == "exhausted"
                    else RunOutcome.COMPLETED
                ),
            )
        return run

    fake_suite.software_architect = architect  # type: ignore[method-assign]


@pytest.fixture
def tool_config_for() -> Callable[..., RunnableConfig]:
    def build(
        root: Path,
        language: str = "python",
        writable: tuple[str, ...] | None = None,
        docs: bool = False,
    ) -> RunnableConfig:
        configurable: dict = {"worktree_path": str(root), "language": language}
        if writable is not None or docs:
            configurable["access_policy"] = AccessPolicy(
                "test", frozenset(writable or ()), docs=docs
            )
        return {"configurable": configurable}

    return build


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


@dataclass
class RunnerFaults:
    """Fail or add side effects to selected (1-based) test-command runs.

    Runs are counted per task worktree by default: setup and integration run
    the suite too, and counting them here would make every existing injection
    index depend on how many full-suite steps planning happens to take.
    """

    infra_on: set[int] = field(default_factory=set)
    mutate_on: dict[int, Callable[[Path], object]] = field(default_factory=dict)
    only_in: Path | None = None
    anywhere: bool = False
    runs: int = 0


LAUNCH_FAILURE = "test command could not start (ENOENT): no such file"


def _is_task_worktree(cwd: Path) -> bool:
    """Session worktrees are `_setup` and `_integration`; tasks are not."""
    name = Path(cwd).name
    return bool(name) and not name.startswith("_")


@pytest.fixture
def runner_faults(monkeypatch: pytest.MonkeyPatch) -> RunnerFaults:
    faults = RunnerFaults()
    original = TestRunner.run

    def run(self: TestRunner, cwd: Path, targets: list[str]) -> TestResult:
        # An explicit scope wins: the caller named the worktree it cares about.
        if faults.only_in is not None:
            if Path(cwd).resolve() != faults.only_in.resolve():
                return original(self, cwd, targets)
        elif not faults.anywhere and not _is_task_worktree(cwd):
            return original(self, cwd, targets)
        faults.runs += 1
        if faults.runs in faults.infra_on:
            return TestResult(
                command=["pytest"],
                exit_code=127,
                outcome=TestOutcome.INFRA_ERROR,
                output=LAUNCH_FAILURE,
            )
        result = original(self, cwd, targets)
        if faults.runs in faults.mutate_on:
            faults.mutate_on[faults.runs](Path(cwd))
        return result

    monkeypatch.setattr(TestRunner, "run", run)
    return faults
