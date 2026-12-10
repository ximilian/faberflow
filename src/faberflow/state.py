"""Pydantic v2 data contracts for graph state and agent outputs."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from pathlib import PurePosixPath
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from faberflow.paths import validate_identifier

TaskVerifyNode = Literal["verify_task", "resume_builder_tests"]
TaskSetupNode = Literal["prepare_dependencies"]
TaskAgentNode = Literal["tdd_build", "review_task"]
MasterVerifyNode = Literal[
    "phase_setup", "run_unit_tests", "final_verification"
]
MasterAgentNode = Literal["reconciliation_agent", "technical_writer"]


def merge_dicts[K, V](
    left: dict[K, V] | None, right: dict[K, V] | None
) -> dict[K, V]:
    return {**(left or {}), **(right or {})}


def utcnow() -> str:
    return datetime.now(UTC).isoformat()


def normalize_repo_path(value: str) -> str:
    path = PurePosixPath(value.replace("\\", "/"))
    if (
        path.is_absolute()
        or ".." in path.parts
        or not path.parts
        or path.parts[0] == ".git"
    ):
        raise ValueError(
            f"path must be relative to the repository root: {value!r}"
        )
    return path.as_posix().removeprefix("./")


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------- agent outputs


class Requirements(_Model):
    summary: str
    user_stories: list[str] = Field(default_factory=list)
    acceptance_criteria: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)


class SymbolStub(_Model):
    symbol: str = Field(description="Declared name; `Type.method` for methods.")
    code: str = Field(
        description=(
            "Exactly one declaration of `symbol`, without imports; function "
            "bodies only signal 'not implemented' in the language's idiom."
        )
    )
    description: str = ""
    mock_behavior: str = ""


class ModuleContract(_Model):
    """Pre-stubbed interface of one module; Faberflow owns its layout."""

    module_path: str = Field(description="Repository-relative source file.")
    doc: str = Field(
        default="",
        description=(
            "Module documentation (Python docstring, Go package comment); "
            "used for new files only."
        ),
    )
    imports: list[str] = Field(
        default_factory=list,
        description="One import per entry, in the language's import syntax.",
    )
    exports: list[str] = Field(
        default_factory=list,
        description=(
            "Names the module exposes as its public API (Python: `__all__`, "
            "may include re-exports; Go: capitalised declared names)."
        ),
    )
    symbols: list[SymbolStub] = Field(default_factory=list)

    @field_validator("module_path")
    @classmethod
    def _normalize(cls, value: str) -> str:
        return normalize_repo_path(value)

    @model_validator(mode="after")
    def _unique_names(self) -> ModuleContract:
        symbols = [s.symbol for s in self.symbols]
        duplicates = sorted({s for s in symbols if symbols.count(s) > 1})
        if duplicates:
            raise ValueError(f"duplicate symbols: {duplicates}")
        invalid = [n for n in self.exports if not n.isidentifier()]
        if invalid:
            raise ValueError(f"exports must be identifiers: {invalid}")
        return self


class TechnicalTask(_Model):
    task_id: str
    title: str
    description: str
    mutates_modules: list[str] = Field(
        min_length=1, description="Module ownership lock."
    )
    test_files: list[str] = Field(min_length=1)
    acceptance_criteria: list[str] = Field(default_factory=list)
    signatures: list[str] = Field(default_factory=list)
    mock_behaviors: list[str] = Field(default_factory=list)
    depends_on: list[str] = Field(
        default_factory=list,
        description=(
            "Earlier task ids whose merged code this task needs at runtime."
        ),
    )

    @field_validator("task_id")
    @classmethod
    def _valid_id(cls, value: str) -> str:
        return validate_identifier(value, "task id")

    @field_validator("depends_on")
    @classmethod
    def _unique_deps(cls, values: list[str]) -> list[str]:
        return list(dict.fromkeys(values))

    @field_validator("mutates_modules", "test_files")
    @classmethod
    def _normalize_paths(cls, values: list[str]) -> list[str]:
        return sorted({normalize_repo_path(v) for v in values})

    @property
    def locked_paths(self) -> frozenset[str]:
        return frozenset(self.mutates_modules) | frozenset(self.test_files)


class ArchitecturePlan(_Model):
    overview: str
    contracts: list[ModuleContract] = Field(default_factory=list)
    tasks: list[TechnicalTask] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_ids(self) -> ArchitecturePlan:
        ids = [t.task_id for t in self.tasks]
        duplicates = sorted({i for i in ids if ids.count(i) > 1})
        if duplicates:
            raise ValueError(f"duplicate task ids: {duplicates}")
        modules = [c.module_path for c in self.contracts]
        repeated = sorted({m for m in modules if modules.count(m) > 1})
        if repeated:
            raise ValueError(
                f"one contract per module; repeated modules: {repeated}"
            )
        return self

    def task(self, task_id: str) -> TechnicalTask:
        for task in self.tasks:
            if task.task_id == task_id:
                return task
        raise KeyError(task_id)


CASE_ID_PATTERN = r"^T\d+-[a-z0-9]+(?:-[a-z0-9]+)*$"


def criterion_id(index: int) -> str:
    """Stable id of the `index`-th (0-based) acceptance criterion."""
    return f"AC{index + 1}"


class TestCase(_Model):
    """One planned test: the reference the builder's tests are checked against.

    `case_id` is how a test is linked back to the plan (a pytest
    `@pytest.mark.case(...)` marker, a Go `t.Run` subtest name), so tests can
    be checked for coverage and attributed to the case they implement.
    """

    __test__ = False

    case_id: str = Field(pattern=CASE_ID_PATTERN)
    criterion: str = Field(
        pattern=r"^AC\d+$",
        description="Acceptance criterion id (`AC1` is the first criterion).",
    )
    given: str = Field(min_length=1)
    when: str = Field(min_length=1)
    then: str = Field(min_length=1)
    expected: str = Field(
        default="",
        description=(
            "Exact literal the test asserts (value or rendered text), "
            "when there is one."
        ),
    )
    kind: Literal["unit", "error"] = "unit"
    batch: int = Field(
        default=1,
        ge=1,
        description=(
            "Build batch (1, 2, ...): the builder writes, passes and "
            "refactors one batch of cases before starting the next."
        ),
    )


class TestPlan(_Model):
    __test__ = False

    task_id: str
    cases: list[TestCase] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_cases(self) -> TestPlan:
        ids = [c.case_id for c in self.cases]
        duplicates = sorted({i for i in ids if ids.count(i) > 1})
        if duplicates:
            raise ValueError(f"duplicate case ids: {duplicates}")
        batches = sorted({c.batch for c in self.cases})
        if batches != list(range(1, len(batches) + 1)):
            raise ValueError(
                f"case batches must be numbered from 1 without gaps: {batches}"
            )
        return self

    @property
    def case_ids(self) -> frozenset[str]:
        return frozenset(c.case_id for c in self.cases)

    @property
    def batches(self) -> list[list[TestCase]]:
        """Cases grouped by build batch, in batch order."""
        count = max(c.batch for c in self.cases)
        return [
            [c for c in self.cases if c.batch == number]
            for number in range(1, count + 1)
        ]


class TestPlanSet(_Model):
    """Structured answer of the test planner: one plan per task."""

    __test__ = False

    plans: list[TestPlan] = Field(min_length=1)


class ProjectContext(_Model):
    language: str
    readme: str = ""
    architecture_doc: str = ""
    style_guide: str = ""
    file_tree: list[str] = Field(default_factory=list)


# ----------------------------------------------------- execution artifacts


class TestOutcome(StrEnum):
    __test__ = False

    PASSED = "passed"
    ASSERTION_FAILURE = "assertion_failure"
    NOT_IMPLEMENTED = "not_implemented"
    COMPILATION_ERROR = "compilation_error"
    # Test code references a name it never imported or defined. Distinct from
    # COMPILATION_ERROR because the file parses and the rest of the suite may
    # be a perfectly valid red state: only the offending test is broken.
    UNDEFINED_NAME = "undefined_name"
    RUNTIME_ERROR = "runtime_error"
    NO_TESTS = "no_tests"
    TIMEOUT = "timeout"
    OUTPUT_LIMIT = "output_limit"
    # The command itself could not run: environment, not code, is at fault.
    INFRA_ERROR = "infra_error"


class TestResult(_Model):
    __test__ = False

    command: list[str]
    exit_code: int
    outcome: TestOutcome
    output: str = Field(
        description="Traceback-filtered output, capped to the token budget."
    )
    duration_seconds: float = 0.0
    failed_before_tests: bool = False
    # For the audit trail only: stripped before the result reaches state.
    raw_output: str = Field(default="", exclude=True, repr=False)

    @property
    def passed(self) -> bool:
        return self.outcome is TestOutcome.PASSED


class RunOutcome(StrEnum):
    """How an agent's tool loop ended; its edits are judged by verification."""

    COMPLETED = "completed"
    # Stopped at `llm.max_tool_iterations` before giving a final answer.
    EXHAUSTED = "exhausted"


class AgentStopCause(StrEnum):
    """Why an agent's execution loop terminated."""

    COMPLETED = "completed"
    MAX_ITERATIONS = "max_iterations"
    MAX_TOOL_CALLS = "max_tool_calls"
    OUTPUT_TRUNCATED = "output_truncated"
    INVESTIGATION_LIMIT = "investigation_limit"
    STALLED_TURNS = "stalled_turns"
    DEGENERATE_TURN = "degenerate_turn"
    RUN_DEADLINE = "run_deadline"


class AgentExecutionSummary(_Model):
    """Structured telemetry of a single agent invocation."""

    stop_cause: AgentStopCause = AgentStopCause.COMPLETED
    turns: int = 0
    executed_tool_calls: int = 0
    read_calls: int = 0
    search_calls: int = 0
    suppressed_calls: int = 0
    reread_calls: int = 0
    effective_writes: int = 0
    elapsed_seconds: float = 0.0
    max_iterations: int = 0
    max_tool_calls: int | None = None
    max_investigation_calls: int | None = None
    max_active_seconds: float | None = None
    model: str = ""
    finish_reason: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0


class TaskReviewVerdict(_Model):
    """Independent review of a task's finished tests and implementation."""

    approved: bool
    summary: str = Field(min_length=1)
    reasons: list[str] = Field(default_factory=list)


class Roadblock(_Model):
    """A blocker the builder cannot fix inside the files it owns."""

    kind: Literal["environment", "plan"]
    details: str = Field(min_length=1)
    attempts: str = ""


class HumanDecision(_Model):
    action: Literal["approve", "reject", "resume", "retry", "abort"]
    feedback: str = ""


class ReplanRequest(_Model):
    """A human asked to revise the approved plan from a blocked task."""

    task_id: str
    reason: str = ""
    feedback: str = ""


class TaskStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    BLOCKED = "blocked"
    COMPLETED = "completed"
    FAILED = "failed"


# Shown wherever a task is blocked on a file it does not own. A task cannot
# take ownership of more files after approval, and its worktree descends from
# the session's setup branch (cut from the base branch when the session
# started), so a base-branch fix reaches it only through `sync-base`.
UNOWNED_FILE_TIP = (
    "A task cannot change a file it does not own, so `resume` and "
    "`reset-worktree` will block again. If the plan itself must change (an "
    "interface, the file ownership or a criterion), choose `replan` in "
    "`faberflow run --resume`: the architect revises the plan with this "
    "reason, unchanged finished tasks are replayed without an LLM, and the "
    "rest is rebuilt from their previous attempts. If the base branch must "
    "change instead (a broken shared file the plan cannot own): 1) commit "
    "the change on the base branch; 2) `faberflow sync-base <task_id>` (or "
    "the sync choice in `faberflow run --resume`); 3) `resume` the task."
)


class RecoveryKind(StrEnum):
    # The test command could not run: fix the environment, not the code.
    INFRA = "infra"
    # The test run changed the repository it was verifying.
    TEST_MUTATION = "test_mutation"
    # An agent run started but never completed; it may have left edits.
    UNCERTAIN_OPERATION = "uncertain_operation"
    # A provider rejected the request before any tool ran; nothing was edited.
    PROVIDER_REJECTED = "provider_rejected"
    # Dependency branches could not be integrated into a task worktree.
    DEPENDENCY_MERGE = "dependency_merge"
    # Stopped before an agent call because a sibling task hit an INFRA error.
    HALTED = "halted"
    # The builder reported a problem outside its files (a broken shared test
    # fixture, a missing dependency): no agent retry can repair it.
    ENVIRONMENT_ROADBLOCK = "environment_roadblock"
    # The builder reported that the approved plan cannot be built as written.
    PLAN_ROADBLOCK = "plan_roadblock"
    # The review could not conclude (allowance spent, no verdict, failed run):
    # a human accepts the work as it is or sends it back to the builder.
    REVIEW_EXHAUSTED = "review_exhausted"


class TaskRecord(_Model):
    task_id: str
    accepted_commit: str = ""
    status: TaskStatus = TaskStatus.PENDING
    branch: str = ""
    worktree_path: str = ""
    summary: str = ""
    error: str = ""
    # Why a blocked task is paused, when the cause is not its own code.
    recovery: RecoveryKind | None = None
    updated_at: str = Field(default_factory=utcnow)


class MergeConflict(_Model):
    task_id: str
    files: list[str] = Field(default_factory=list)
    details: str = ""


class SuiteBaseline(_Model):
    """The full suite's verdict on a commit, before any stubs were written.

    Setup compares the suite before and after applying the interface contracts,
    so a failure introduced by a stub is reported against the plan instead of
    being blamed on whichever task merged first. The ids are kept (not just a
    digest) because attribution needs set arithmetic, not equality.
    """

    __test__ = False

    commit: str
    outcome: TestOutcome
    failing: list[str] = Field(default_factory=list)


class TaskRecovery(_Model):
    kind: RecoveryKind
    resume_node: TaskSetupNode | TaskVerifyNode | TaskAgentNode
    operation: str = ""
    attempt: int = 0


class MasterRecovery(_Model):
    kind: RecoveryKind
    resume_node: MasterVerifyNode | MasterAgentNode
    operation: str = ""
    attempt: int = 0
    worktree: str = ""


# ---------------------------------------------------------- graph states


class TDDTaskState(_Model):
    session_id: str
    task: TechnicalTask
    contracts: list[ModuleContract] = Field(default_factory=list)
    worktree_path: str
    branch: str
    dependency_commits: list[str] = Field(default_factory=list)
    # Accepted commit replayed instead of building (see TaskDispatch).
    carry_commit: str = ""
    # Worktree HEAD once dependencies are merged: the interface to preserve.
    start_commit: str = ""
    # The approved test plan the task's tests are checked against.
    test_plan: TestPlan | None = None
    status: TaskStatus = TaskStatus.RUNNING
    route: str = ""

    latest_test_result: TestResult | None = None
    paused_test_files: list[str] = Field(default_factory=list)
    feedback: str = ""

    # Builds the deterministic checks or the reviewer sent back.
    build_retries: int = 0
    # Reviewer runs spent on this task.
    reviews_used: int = 0
    review: TaskReviewVerdict | None = None
    # Set when the builder gave up on a blocker outside its files.
    roadblock: Roadblock | None = None
    # Per-case result of the final tests run against the original stubs.
    control_evidence: str = ""

    blocker_reason: str = ""
    human_decision: HumanDecision | None = None
    recovery: TaskRecovery | None = None
    # Commit holding the verified tests and implementation.
    build_commit: str = ""
    summary: str = ""
    last_outcome: RunOutcome = RunOutcome.COMPLETED
    last_stop_cause: AgentStopCause = AgentStopCause.COMPLETED
    # Checkpointed counter that makes agent operation ids replay-stable.
    agent_runs: int = 0


class TaskDispatch(_Model):
    session_id: str
    task: TechnicalTask
    contracts: list[ModuleContract] = Field(default_factory=list)
    test_plan: TestPlan | None = None
    base_commit: str
    # Accepted dependency revisions to merge into the fresh worktree.
    dependency_commits: list[str] = Field(default_factory=list)
    # Accepted commit of an unchanged task carried over by a re-plan.
    carry_commit: str = ""
    # Archived head of this task's attempt under a superseded plan.
    prior_attempt: str = ""


class MasterPhase(StrEnum):
    PLANNING = "planning"
    AWAITING_APPROVAL = "awaiting_approval"
    EXECUTING = "executing"
    RECONCILING = "reconciling"
    AWAITING_INTEGRATION = "awaiting_integration"
    DOCUMENTING = "documenting"
    COMPLETED = "completed"
    ABORTED = "aborted"


class MasterState(_Model):
    session_id: str
    objective: str
    phase: MasterPhase = MasterPhase.PLANNING
    route: str = ""

    context: ProjectContext | None = None
    requirements: Requirements | None = None
    plan: ArchitecturePlan | None = None
    # One approved test plan per task, produced after the architecture plan.
    test_plans: list[TestPlan] = Field(default_factory=list)
    test_plan_attempts: int = 0
    rejected_test_plans: list[TestPlan] = Field(default_factory=list)
    plan_feedback: str = ""
    # Invalid attempts in the current planning cycle and why they failed.
    plan_attempts: int = 0
    plan_diagnostics: str = ""
    # A run that spent its exploration budget and answered with stand-in text
    # gets one tool-less retry per cycle without costing a plan attempt; it is
    # fed the files that run read, which are recorded here until it runs.
    plan_exhausted_retries: int = 0
    plan_inspected: list[str] = Field(default_factory=list)
    # Plans rejected because their stubs broke the suite. Counted separately:
    # a plan can satisfy every static check and still be unsafe to stub, and a
    # successful re-plan resets `plan_attempts` but must not reset this.
    setup_attempts: int = 0
    # Base-branch commit the plan was made against; setup branches from it.
    planning_base: str = ""
    base_commit: str = ""
    setup_commit: str = ""
    # The suite as it stood before the interface stubs, for attribution.
    setup_baseline: SuiteBaseline | None = None

    task_approval: HumanDecision | None = None
    tasks: Annotated[dict[str, TaskRecord], merge_dicts] = Field(
        default_factory=dict
    )

    integration_branch: str = ""
    integration_path: str = ""
    merge_queue: list[str] = Field(default_factory=list)
    merged: list[str] = Field(default_factory=list)
    current_merge: str = ""
    merge_conflict: MergeConflict | None = None
    conflict_decision: HumanDecision | None = None
    verification_decision: HumanDecision | None = None
    recovery: MasterRecovery | None = None
    reconcile_retries: int = 0
    latest_test_result: TestResult | None = None

    integration_decision: HumanDecision | None = None
    verified_commit: str = ""
    approved_commit: str = ""
    docs_summary: str = ""
    # Re-planning after execution started. A request is set by a human at the
    # blocked-tasks gate; the plan it supersedes is kept so finished tasks
    # whose specification did not change can be replayed instead of rebuilt.
    replan_request: ReplanRequest | None = None
    replans: int = 0
    superseded_plan: ArchitecturePlan | None = None
    superseded_test_plans: list[TestPlan] = Field(default_factory=list)
    # Accepted commits of the superseded plan's finished tasks.
    carry_commits: dict[str, str] = Field(default_factory=dict)
    # Archived head (including uncommitted work) of every superseded task.
    prior_attempts: dict[str, str] = Field(default_factory=dict)
    # task_id -> accepted commit replayed for the plan awaiting approval.
    replan_kept: dict[str, str] = Field(default_factory=dict)
    # Checkpointed counter that makes agent operation ids replay-stable.
    agent_runs: int = 0
    error: str = ""


STATE_TYPES: tuple[type[BaseModel], ...] = (
    Requirements,
    SymbolStub,
    ModuleContract,
    TechnicalTask,
    ArchitecturePlan,
    TestCase,
    TestPlan,
    TestPlanSet,
    ProjectContext,
    TestResult,
    AgentExecutionSummary,
    TaskReviewVerdict,
    Roadblock,
    HumanDecision,
    TaskRecord,
    ReplanRequest,
    MergeConflict,
    SuiteBaseline,
    TaskRecovery,
    MasterRecovery,
    TDDTaskState,
    TaskDispatch,
    MasterState,
)
ENUM_TYPES: tuple[type[StrEnum], ...] = (
    TestOutcome,
    TaskStatus,
    MasterPhase,
    RecoveryKind,
    RunOutcome,
    AgentStopCause,
)
