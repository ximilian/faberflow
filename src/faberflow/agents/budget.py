"""Shared execution budget and stop-cause tracking across agent engines.

Coding roles must make tangible progress (a content-changing edit or a formal
test-defect report) within a bounded investigation window instead of reading
or searching indefinitely. Read-only planning and review roles are bounded by
time, total tool executions, and turns without requiring writes.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

from faberflow.state import AgentStopCause

INVESTIGATION_NOTE = (
    "Stopped after reaching the investigation limit without a "
    "content-changing edit."
)
PLANNING_INVESTIGATION_NOTE = (
    "Stopped after reaching the planning investigation limit."
)
OUTPUT_TRUNCATED_NOTE = (
    "Stopped after the model response hit the output token limit before "
    "calling a tool or completing."
)
DEADLINE_NOTE = "Stopped after reaching the agent run time limit."
TOOL_LIMIT_NOTE = "Stopped at the tool-call limit."
DEFECT_REPORTED_NOTE = "Reported a suspected test defect."

INVESTIGATIVE_TOOLS = frozenset(
    {"read_file", "search_codebase", "inspect_ast_exports"}
)


@dataclass(frozen=True)
class ExecutionBudget:
    """Per-run execution ceilings shared by LangChain and Copilot engines."""

    max_iterations: int = 25
    max_tool_calls: int | None = None
    max_investigation_calls: int | None = None
    investigation_warn_at: int | None = None
    max_active_seconds: float | None = None
    # Final structured call floor; the tool loop may have spent the budget.
    structured_min_seconds: float | None = None
    require_mutation_progress: bool = False
    # Read-only planner: every tool call is investigation, and the warning
    # tells it to answer rather than to edit.
    planning: bool = False

    @classmethod
    def for_coding(
        cls,
        *,
        max_iterations: int = 25,
        max_tool_calls: int = 60,
        max_investigation_calls: int = 12,
        investigation_warn_at: int = 8,
        max_active_seconds: float | None = 300.0,
    ) -> ExecutionBudget:
        return cls(
            max_iterations=max_iterations,
            max_tool_calls=max_tool_calls,
            max_investigation_calls=max_investigation_calls,
            investigation_warn_at=investigation_warn_at,
            max_active_seconds=max_active_seconds,
            require_mutation_progress=True,
        )

    @classmethod
    def for_readonly(
        cls,
        *,
        max_iterations: int = 25,
        max_tool_calls: int | None = None,
        max_active_seconds: float | None = None,
        structured_min_seconds: float | None = None,
    ) -> ExecutionBudget:
        return cls(
            max_iterations=max_iterations,
            max_tool_calls=max_tool_calls,
            max_active_seconds=max_active_seconds,
            structured_min_seconds=structured_min_seconds,
            require_mutation_progress=False,
        )

    @classmethod
    def for_planning(
        cls,
        *,
        max_iterations: int = 25,
        max_investigation_calls: int = 40,
        investigation_warn_at: int = 24,
        max_active_seconds: float | None = 900.0,
    ) -> ExecutionBudget:
        return cls(
            max_iterations=max_iterations,
            max_investigation_calls=max_investigation_calls,
            investigation_warn_at=investigation_warn_at,
            max_active_seconds=max_active_seconds,
            require_mutation_progress=True,
            planning=True,
        )


@dataclass
class BudgetTracker:
    """Mutable runtime counters for one agent invocation."""

    budget: ExecutionBudget
    clock: Callable[[], float] = time.monotonic
    started_at: float = field(init=False)
    turns: int = 0
    executed_tool_calls: int = 0
    read_calls: int = 0
    search_calls: int = 0
    suppressed_calls: int = 0
    reread_calls: int = 0
    effective_writes: int = 0
    investigation_streak: int = 0
    warned_investigation: bool = False
    stop_cause: AgentStopCause = AgentStopCause.COMPLETED
    stop_note: str = ""
    last_finish_reason: str = ""
    model: str = ""

    def __post_init__(self) -> None:
        self.started_at = self.clock()
        self._full_reads: set[str] = set()

    def record_full_read(self, path: str) -> None:
        """Count a whole-file read of a path this run already read."""
        if path in self._full_reads:
            self.reread_calls += 1
        self._full_reads.add(path)

    @property
    def elapsed_seconds(self) -> float:
        return max(0.0, self.clock() - self.started_at)

    def remaining_seconds(self, *, floor: float | None = None) -> float | None:
        if self.budget.max_active_seconds is None:
            return None
        rem = self.budget.max_active_seconds - self.elapsed_seconds
        if floor is not None:
            rem = max(rem, floor)
        return max(0.0, rem)

    def clamp_deadline(
        self, call_deadline: float | None, *, floor: float | None = None
    ) -> float | None:
        rem = self.remaining_seconds(floor=floor)
        if rem is None:
            return call_deadline
        if call_deadline is None:
            return rem
        return min(call_deadline, rem)

    def check_deadline(self, *, floor: float | None = None) -> bool:
        rem = self.remaining_seconds(floor=floor)
        if rem is not None and rem <= 0.0:
            self.mark_stopped(AgentStopCause.RUN_DEADLINE, DEADLINE_NOTE)
            return True
        return False

    def record_turn(
        self, *, finish_reason: str | None = None, model: str | None = None
    ) -> None:
        self.turns += 1
        if finish_reason:
            self.last_finish_reason = str(finish_reason)
        if model:
            self.model = str(model)

    def record_suppressed(self, count: int = 1) -> None:
        self.suppressed_calls += count

    def can_execute_tool(self) -> tuple[bool, str]:
        if self.check_deadline():
            return False, DEADLINE_NOTE
        limit = self.budget.max_tool_calls
        if limit is not None and self.executed_tool_calls >= limit:
            self.mark_stopped(
                AgentStopCause.MAX_TOOL_CALLS,
                f"tool call limit ({limit}) reached; "
                "give your final answer now",
            )
            return (
                False,
                f"tool call limit ({limit}) reached; "
                "give your final answer now",
            )
        return True, ""

    def record_tool(
        self,
        name: str,
        *,
        is_error: bool,
        mutated: bool = False,
        reported_defect: bool = False,
    ) -> None:
        self.executed_tool_calls += 1
        if name in ("read_file", "inspect_ast_exports"):
            self.read_calls += 1
        elif name == "search_codebase":
            self.search_calls += 1

        if reported_defect and not is_error:
            self.investigation_streak = 0
            self.mark_stopped(
                AgentStopCause.TEST_DEFECT_REPORTED, DEFECT_REPORTED_NOTE
            )
            return

        if mutated and not is_error:
            self.effective_writes += 1
            self.investigation_streak = 0
            self.warned_investigation = False
            return

        if self.budget.require_mutation_progress:
            if name in INVESTIGATIVE_TOOLS and is_error:
                # A failed read/search (e.g. a guessed path that does not
                # exist) returned no content; total tool calls still cap the
                # run, so do not burn the investigation budget on it.
                return
            # Investigative calls and failed/no-op writes do not constitute
            # mutation progress, so they advance the streak toward the ceiling.
            self.investigation_streak += 1

    def investigation_exhausted(self) -> bool:
        if not self.budget.require_mutation_progress:
            return False
        limit = self.budget.max_investigation_calls
        return limit is not None and self.investigation_streak >= limit

    def should_warn_investigation(self) -> bool:
        if (
            not self.budget.require_mutation_progress
            or self.warned_investigation
            or self.budget.investigation_warn_at is None
        ):
            return False
        if self.investigation_exhausted():
            return False
        if self.investigation_streak >= self.budget.investigation_warn_at:
            self.warned_investigation = True
            return True
        return False

    def investigation_warning(self) -> str:
        """Warning for a read-only planner nearing its investigation cap."""
        return (
            f"You have made {self.investigation_streak}/"
            f"{self.budget.max_investigation_calls} investigative tool calls. "
            "Stop reading: the files you need are in `## Current file "
            "views`. Return the complete plan now."
        )

    def check_investigation_limit(self) -> bool:
        if self.investigation_exhausted():
            self.mark_stopped(
                AgentStopCause.INVESTIGATION_LIMIT,
                PLANNING_INVESTIGATION_NOTE
                if self.budget.planning
                else INVESTIGATION_NOTE,
            )
            return True
        return False

    def mark_stopped(self, cause: AgentStopCause, note: str = "") -> None:
        if self.stop_cause is AgentStopCause.COMPLETED:
            self.stop_cause = cause
            self.stop_note = note
