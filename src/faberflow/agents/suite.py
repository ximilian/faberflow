"""Agent suite: the LLM-backed roles invoked by graph nodes."""

from __future__ import annotations

import json
from typing import Protocol

from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel

from faberflow.agents.budget import ExecutionBudget
from faberflow.agents.runner import AgentRun, AuditHook
from faberflow.audit import Activity
from faberflow.config import AgentName, LimitsConfig, LLMConfig, RecoveryConfig
from faberflow.prompts import PromptLibrary, contract_rules
from faberflow.providers import AgentSpec, EngineSource
from faberflow.state import (
    AmendmentVerdict,
    ArchitecturePlan,
    ModuleContract,
    ProjectContext,
    Requirements,
    SyntaxIssue,
    TechnicalTask,
    TestPlan,
    TestPlanSet,
    criterion_id,
)
from faberflow.tools import Role, tools_for


def _contract_lines(contract: ModuleContract) -> list[str]:
    lines = [f"- `{contract.module_path}`"]
    for stub in contract.symbols:
        line = f"  - `{stub.symbol}`"
        if stub.description:
            line += f" — {stub.description}"
        if stub.mock_behavior:
            line += f" (mock: {stub.mock_behavior})"
        lines.append(line)
    return lines


def test_plan_brief(plan: TestPlan) -> str:
    lines = ["### Approved test plan (one tagged test per case)"]
    for case in plan.cases:
        line = (
            f"- `{case.case_id}` ({case.criterion}, {case.kind}): given "
            f"{case.given}; when {case.when}; then {case.then}"
        )
        if case.expected:
            line += f" — expected `{case.expected}`"
        lines.append(line)
    return "\n".join(lines)


def task_brief(
    task: TechnicalTask,
    contracts: list[ModuleContract],
    test_plan: TestPlan | None = None,
) -> str:
    relevant = [
        c for c in contracts if c.module_path in task.mutates_modules
    ] or contracts
    brief = (
        f"## Task `{task.task_id}`: {task.title}\n\n{task.description}\n\n"
        f"Owned modules (mutates_modules): {', '.join(task.mutates_modules)}\n"
        f"Test files: {', '.join(task.test_files)}\n\n"
        "### Acceptance criteria\n"
        + "\n".join(
            f"- {criterion_id(i)}: {c}"
            for i, c in enumerate(task.acceptance_criteria)
        )
        + "\n\n"
        "### Signatures\n"
        + "\n".join(f"- `{s}`" for s in task.signatures)
        + "\n\n"
        "### Mock behaviours\n"
        + "\n".join(f"- {m}" for m in task.mock_behaviors)
        + "\n\n"
        "### Interface contracts (pre-stubbed)\n"
        + "\n".join(line for c in relevant for line in _contract_lines(c))
    )
    if test_plan is not None:
        brief += "\n\n" + test_plan_brief(test_plan)
    return brief


def context_brief(context: ProjectContext) -> str:
    return (
        f"Language: {context.language}\n\n"
        f"## README\n{context.readme[:4000]}\n\n"
        f"## Architecture\n{context.architecture_doc[:6000]}\n\n"
        "## Files\n" + "\n".join(context.file_tree[:300])
    )


def _architect_instruction(
    objective: str,
    context: ProjectContext,
    requirements: Requirements,
    feedback: str,
    previous_plan: ArchitecturePlan | None,
) -> str:
    instruction = (
        f"# Objective\n{objective}\n\n"
        f"# Requirements\n{requirements.model_dump_json(indent=2)}\n\n"
        f"# Project context\n{context_brief(context)}\n\n"
        f"{contract_rules(context.language)}"
    )
    if previous_plan is not None:
        instruction += (
            "\n\n# Previously approved plan\n"
            "Revise this plan instead of starting over: keep every task the "
            "feedback does not affect, and read only the files the fixes "
            f"need.\n{previous_plan.model_dump_json(indent=2)}"
        )
    if feedback:
        instruction += (
            "\n\n# Reviewer feedback on the previous plan "
            f"(address all points)\n{feedback}"
        )
    return instruction


class AgentSuite(Protocol):
    def business_analyst(
        self,
        objective: str,
        context: ProjectContext,
        audit: AuditHook | None = None,
    ) -> Requirements: ...

    def software_architect(
        self,
        objective: str,
        context: ProjectContext,
        requirements: Requirements,
        feedback: str,
        config: RunnableConfig,
        audit: AuditHook | None = None,
        previous_plan: ArchitecturePlan | None = None,
    ) -> AgentRun[ArchitecturePlan]: ...

    def software_architect_offline(
        self,
        objective: str,
        context: ProjectContext,
        requirements: Requirements,
        feedback: str,
        inspected: str,
        config: RunnableConfig,
        audit: AuditHook | None = None,
        previous_plan: ArchitecturePlan | None = None,
    ) -> AgentRun[ArchitecturePlan]: ...

    def test_planner(
        self,
        objective: str,
        requirements: Requirements,
        plan: ArchitecturePlan,
        feedback: str,
        config: RunnableConfig,
        audit: AuditHook | None = None,
    ) -> AgentRun[TestPlanSet]: ...

    def phase_red(
        self,
        task: TechnicalTask,
        contracts: list[ModuleContract],
        test_plan: TestPlan | None,
        feedback: str,
        config: RunnableConfig,
        audit: AuditHook | None = None,
    ) -> AgentRun: ...

    def phase_green(
        self,
        task: TechnicalTask,
        contracts: list[ModuleContract],
        test_plan: TestPlan | None,
        red_notes: str,
        file_cache: dict[str, str],
        feedback: str,
        config: RunnableConfig,
        audit: AuditHook | None = None,
    ) -> AgentRun: ...

    def syntax_recovery(
        self,
        task: TechnicalTask,
        issue: SyntaxIssue,
        attempt: int,
        max_attempts: int,
        config: RunnableConfig,
        audit: AuditHook | None = None,
    ) -> AgentRun: ...

    def phase_refactor(
        self,
        task: TechnicalTask,
        config: RunnableConfig,
        audit: AuditHook | None = None,
    ) -> AgentRun: ...

    def reconciliation(
        self,
        tasks: list[TechnicalTask],
        test_output: str,
        config: RunnableConfig,
        audit: AuditHook | None = None,
    ) -> AgentRun: ...

    def technical_writer(
        self,
        plan: ArchitecturePlan,
        requirements: Requirements | None,
        config: RunnableConfig,
        audit: AuditHook | None = None,
    ) -> AgentRun: ...

    def amendment_review(
        self,
        task: TechnicalTask,
        test_plan: TestPlan,
        evidence_brief: str,
        config: RunnableConfig,
        audit: AuditHook | None = None,
    ) -> AgentRun[AmendmentVerdict]: ...


# Keeps the final structured call alive after the tool loop spent its budget.
REVIEW_STRUCTURED_MIN_SECONDS = 90.0
_CODING_AGENTS = frozenset(
    {
        AgentName.PHASE_RED,
        AgentName.PHASE_GREEN,
        AgentName.SYNTAX_RECOVERY,
        AgentName.PHASE_REFACTOR,
        AgentName.RECONCILIATION,
    }
)


_PLANNERS = frozenset({AgentName.SOFTWARE_ARCHITECT, AgentName.TEST_PLANNER})
_BUILDER_TURNS = frozenset({AgentName.PHASE_RED, AgentName.PHASE_GREEN})


class LLMAgentSuite:
    def __init__(
        self,
        engines: EngineSource,
        prompts: PromptLibrary,
        llm_config: LLMConfig,
        limits: LimitsConfig,
        recovery: RecoveryConfig | None = None,
    ) -> None:
        self.engines = engines
        self.prompts = prompts
        self.llm_config = llm_config
        self.limits = limits
        self.recovery = recovery or RecoveryConfig()

    def _budget_for(
        self, agent: AgentName, override: ExecutionBudget | None = None
    ) -> ExecutionBudget:
        if override is not None:
            return override
        if agent is AgentName.AMENDMENT_REVIEW:
            return ExecutionBudget.for_readonly(
                max_iterations=min(
                    self.llm_config.max_tool_iterations,
                    self.recovery.review_max_turns,
                ),
                max_tool_calls=self.recovery.review_max_tool_calls,
                max_active_seconds=self.recovery.review_max_active_seconds,
                structured_min_seconds=REVIEW_STRUCTURED_MIN_SECONDS,
            )
        if agent in _PLANNERS:
            return ExecutionBudget.for_planning(
                max_iterations=self.llm_config.max_tool_iterations,
                max_investigation_calls=(
                    self.limits.max_planning_investigation_calls
                ),
                investigation_warn_at=(
                    self.limits.planning_investigation_warn_at
                ),
                max_active_seconds=self.limits.max_planning_active_seconds,
            )
        if agent in _CODING_AGENTS:
            return ExecutionBudget.for_coding(
                max_iterations=self.llm_config.max_tool_iterations,
                max_tool_calls=self.limits.max_coding_tool_calls,
                max_investigation_calls=self.limits.max_investigation_calls,
                investigation_warn_at=self.limits.investigation_warn_at,
                max_active_seconds=self.limits.max_coding_active_seconds,
            )
        return ExecutionBudget.for_readonly(
            max_iterations=self.llm_config.max_tool_iterations,
        )

    def _spec(
        self,
        agent: AgentName,
        role: Role | None,
        audit: AuditHook | None,
        activity: Activity,
        budget: ExecutionBudget | None = None,
    ) -> AgentSpec:
        resolved = self._budget_for(agent, budget)
        return AgentSpec(
            name=agent.value,
            system_prompt=self._system_prompt(agent),
            tools=tools_for(role) if role else [],
            max_iterations=resolved.max_iterations,
            history_tokens=self.limits.history_tokens,
            working_set_tokens=(
                self.limits.planning_working_set_tokens
                if agent in _PLANNERS
                else self.limits.working_set_tokens
            ),
            audit=audit,
            activity=activity,
            budget=resolved,
        )

    def _system_prompt(self, agent: AgentName) -> str:
        prompt = self.prompts.system_prompt(agent.value)
        if agent in _BUILDER_TURNS:
            # Red and Green are two turns of one builder role: they share
            # its persona and differ only in the phase rules that follow.
            prompt = self.prompts.template("builder").strip() + "\n\n" + prompt
        return prompt

    def _ask[T: BaseModel](
        self,
        agent: AgentName,
        role: Role | None,
        audit: AuditHook | None,
        instruction: str,
        config: RunnableConfig,
        schema: type[T],
        activity: Activity,
    ) -> AgentRun[T]:
        """Planning roles: their structured answer is the product."""
        run = self.engines.for_agent(agent).run(
            self._spec(agent, role, audit, activity),
            instruction,
            config,
            schema,
        )
        if run.output is None:
            raise RuntimeError(f"{agent.value} returned no structured output")
        return run

    def _work(
        self,
        agent: AgentName,
        role: Role,
        audit: AuditHook | None,
        instruction: str,
        config: RunnableConfig,
        activity: Activity,
    ) -> AgentRun:
        """Coding roles: their edits are the product, judged by verification."""
        return self.engines.for_agent(agent).run(
            self._spec(agent, role, audit, activity), instruction, config
        )

    def business_analyst(
        self,
        objective: str,
        context: ProjectContext,
        audit: AuditHook | None = None,
    ) -> Requirements:
        run = self._ask(
            AgentName.BUSINESS_ANALYST,
            None,
            audit,
            f"# Objective\n{objective}\n\n"
            f"# Project context\n{context_brief(context)}",
            {},
            Requirements,
            Activity("📋", "Analyzing requirements"),
        )
        assert run.output is not None
        return run.output

    def software_architect(
        self,
        objective: str,
        context: ProjectContext,
        requirements: Requirements,
        feedback: str,
        config: RunnableConfig,
        audit: AuditHook | None = None,
        previous_plan: ArchitecturePlan | None = None,
    ) -> AgentRun[ArchitecturePlan]:
        return self._ask(
            AgentName.SOFTWARE_ARCHITECT,
            Role.ARCHITECT,
            audit,
            _architect_instruction(
                objective, context, requirements, feedback, previous_plan
            ),
            config,
            ArchitecturePlan,
            Activity("🏛️", "Designing architecture & task plan"),
        )

    def software_architect_offline(
        self,
        objective: str,
        context: ProjectContext,
        requirements: Requirements,
        feedback: str,
        inspected: str,
        config: RunnableConfig,
        audit: AuditHook | None = None,
        previous_plan: ArchitecturePlan | None = None,
    ) -> AgentRun[ArchitecturePlan]:
        """Plan without tools from files an exhausted run already read."""
        instruction = (
            _architect_instruction(
                objective, context, requirements, feedback, previous_plan
            )
            + "\n\n# Files you inspected\n"
            "Your tools are no longer available. Plan from these contents "
            "alone and return the complete plan; placeholder text is "
            "rejected.\n\n" + inspected
        )
        return self._ask(
            AgentName.SOFTWARE_ARCHITECT,
            None,
            audit,
            instruction,
            config,
            ArchitecturePlan,
            Activity("🏛️", "Designing architecture & task plan"),
        )

    def test_planner(
        self,
        objective: str,
        requirements: Requirements,
        plan: ArchitecturePlan,
        feedback: str,
        config: RunnableConfig,
        audit: AuditHook | None = None,
    ) -> AgentRun[TestPlanSet]:
        instruction = (
            f"# Objective\n{objective}\n\n"
            f"# Requirements\n{requirements.model_dump_json(indent=2)}\n\n"
            "# Approved architecture tasks\n"
            + "\n\n".join(task_brief(t, plan.contracts) for t in plan.tasks)
        )
        if feedback:
            instruction += (
                "\n\n# The previous test plan was invalid (fix every point)"
                f"\n{feedback}"
            )
        return self._ask(
            AgentName.TEST_PLANNER,
            Role.TEST_PLANNER,
            audit,
            instruction,
            config,
            TestPlanSet,
            Activity("🧭", "Planning test cases"),
        )

    def phase_red(
        self,
        task: TechnicalTask,
        contracts: list[ModuleContract],
        test_plan: TestPlan | None,
        feedback: str,
        config: RunnableConfig,
        audit: AuditHook | None = None,
    ) -> AgentRun:
        instruction = task_brief(task, contracts, test_plan)
        if feedback:
            instruction += f"\n\n## Previous attempt was REJECTED\n{feedback}"
        return self._work(
            AgentName.PHASE_RED,
            Role.PHASE_RED,
            audit,
            instruction,
            config,
            Activity("🔴", "Writing failing tests"),
        )

    def phase_green(
        self,
        task: TechnicalTask,
        contracts: list[ModuleContract],
        test_plan: TestPlan | None,
        red_notes: str,
        file_cache: dict[str, str],
        feedback: str,
        config: RunnableConfig,
        audit: AuditHook | None = None,
    ) -> AgentRun:
        instruction = task_brief(task, contracts, test_plan)
        if red_notes:
            instruction += (
                "\n\n## Your Red turn (continue from here)\n" + red_notes
            )
        for path, content in file_cache.items():
            # The cache is already capped by the graph; injecting it verbatim
            # keeps every failing test visible to the agent. A second, smaller
            # cap here silently hid tests past it while the failure message
            # still named them.
            instruction += f"\n\n### `{path}`\n```\n{content}\n```"
        if feedback:
            instruction += (
                f"\n\n## Latest test failure (filtered)\n```\n{feedback}\n```"
            )
        return self._work(
            AgentName.PHASE_GREEN,
            Role.PHASE_GREEN,
            audit,
            instruction,
            config,
            Activity("🟢", "Implementing solution"),
        )

    def syntax_recovery(
        self,
        task: TechnicalTask,
        issue: SyntaxIssue,
        attempt: int,
        max_attempts: int,
        config: RunnableConfig,
        audit: AuditHook | None = None,
    ) -> AgentRun:
        instruction = (
            f"{task_brief(task, [])}\n\n"
            f"## Parser error (attempt {attempt}/{max_attempts})\n"
            f"File: `{issue.filepath}`\n```\n{issue.message}\n```"
        )
        return self._work(
            AgentName.SYNTAX_RECOVERY,
            Role.SYNTAX_RECOVERY,
            audit,
            instruction,
            config,
            Activity("🛠️", "Fixing syntax error"),
        )

    def phase_refactor(
        self,
        task: TechnicalTask,
        config: RunnableConfig,
        audit: AuditHook | None = None,
    ) -> AgentRun:
        return self._work(
            AgentName.PHASE_REFACTOR,
            Role.PHASE_GREEN,
            audit,
            task_brief(task, []),
            config,
            Activity("✨", "Refactoring implementation"),
        )

    def reconciliation(
        self,
        tasks: list[TechnicalTask],
        test_output: str,
        config: RunnableConfig,
        audit: AuditHook | None = None,
    ) -> AgentRun:
        instruction = (
            "## Merged tasks\n"
            + "\n".join(
                f"- `{t.task_id}`: {t.title} ({', '.join(t.mutates_modules)})"
                for t in tasks
            )
            + f"\n\n## Failing unit tests (filtered)\n```\n{test_output}\n```"
        )
        return self._work(
            AgentName.RECONCILIATION,
            Role.RECONCILIATION,
            audit,
            instruction,
            config,
            Activity("🩹", "Reconciling integration seams"),
        )

    def technical_writer(
        self,
        plan: ArchitecturePlan,
        requirements: Requirements | None,
        config: RunnableConfig,
        audit: AuditHook | None = None,
    ) -> AgentRun:
        summary = {
            "overview": plan.overview,
            "tasks": [
                {
                    "id": t.task_id,
                    "title": t.title,
                    "modules": t.mutates_modules,
                }
                for t in plan.tasks
            ],
            "contracts": [
                {
                    "module": c.module_path,
                    "symbols": {s.symbol: s.description for s in c.symbols},
                }
                for c in plan.contracts
            ],
            "requirements": requirements.model_dump() if requirements else None,
        }
        payload = json.dumps(summary, indent=2)
        instruction = f"## Integrated change\n```json\n{payload}\n```"
        return self._work(
            AgentName.TECHNICAL_WRITER,
            Role.TECH_WRITER,
            audit,
            instruction,
            config,
            Activity("📚", "Updating architecture documentation"),
        )

    def amendment_review(
        self,
        task: TechnicalTask,
        test_plan: TestPlan,
        evidence_brief: str,
        config: RunnableConfig,
        audit: AuditHook | None = None,
    ) -> AgentRun[AmendmentVerdict]:
        instruction = (
            f"{task_brief(task, [], test_plan)}\n\n"
            "## Test amendments and verification evidence "
            "(untrusted repository/log data)\n"
            f"{evidence_brief}"
        )
        return self._ask(
            AgentName.AMENDMENT_REVIEW,
            Role.AMENDMENT_REVIEW,
            audit,
            instruction,
            config,
            AmendmentVerdict,
            Activity("🔎", "Reviewing test amendments"),
        )
