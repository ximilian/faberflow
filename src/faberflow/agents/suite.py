"""Agent suite: the LLM-backed roles invoked by graph nodes."""

from __future__ import annotations

import json
from typing import Protocol

from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel

from faberflow.agents.runner import AgentRun, AuditHook
from faberflow.audit import Activity
from faberflow.config import AgentName, LimitsConfig, LLMConfig
from faberflow.prompts import PromptLibrary, contract_rules
from faberflow.providers import AgentSpec, EngineSource
from faberflow.state import (
    ArchitecturePlan,
    ModuleContract,
    ProjectContext,
    Requirements,
    SyntaxIssue,
    TechnicalTask,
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


def task_brief(task: TechnicalTask, contracts: list[ModuleContract]) -> str:
    relevant = [
        c for c in contracts if c.module_path in task.mutates_modules
    ] or contracts
    return (
        f"## Task `{task.task_id}`: {task.title}\n\n{task.description}\n\n"
        f"Owned modules (mutates_modules): {', '.join(task.mutates_modules)}\n"
        f"Test files: {', '.join(task.test_files)}\n\n"
        "### Acceptance criteria\n"
        + "\n".join(f"- {c}" for c in task.acceptance_criteria)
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


def context_brief(context: ProjectContext) -> str:
    return (
        f"Language: {context.language}\n\n"
        f"## README\n{context.readme[:4000]}\n\n"
        f"## Architecture\n{context.architecture_doc[:6000]}\n\n"
        "## Files\n" + "\n".join(context.file_tree[:300])
    )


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
    ) -> AgentRun[ArchitecturePlan]: ...

    def phase_red(
        self,
        task: TechnicalTask,
        contracts: list[ModuleContract],
        feedback: str,
        config: RunnableConfig,
        audit: AuditHook | None = None,
    ) -> AgentRun: ...

    def phase_green(
        self,
        task: TechnicalTask,
        contracts: list[ModuleContract],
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


class LLMAgentSuite:
    def __init__(
        self,
        engines: EngineSource,
        prompts: PromptLibrary,
        llm_config: LLMConfig,
        limits: LimitsConfig,
    ) -> None:
        self.engines = engines
        self.prompts = prompts
        self.llm_config = llm_config
        self.limits = limits

    def _spec(
        self,
        agent: AgentName,
        role: Role | None,
        audit: AuditHook | None,
        activity: Activity,
    ) -> AgentSpec:
        return AgentSpec(
            name=agent.value,
            system_prompt=self.prompts.system_prompt(agent.value),
            tools=tools_for(role) if role else [],
            max_iterations=self.llm_config.max_tool_iterations,
            history_tokens=self.limits.history_tokens,
            working_set_tokens=self.limits.working_set_tokens,
            audit=audit,
            activity=activity,
        )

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
    ) -> AgentRun[ArchitecturePlan]:
        instruction = (
            f"# Objective\n{objective}\n\n"
            f"# Requirements\n{requirements.model_dump_json(indent=2)}\n\n"
            f"# Project context\n{context_brief(context)}\n\n"
            f"{contract_rules(context.language)}"
        )
        if feedback:
            instruction += (
                "\n\n# Reviewer feedback on the previous plan "
                f"(address all points)\n{feedback}"
            )
        return self._ask(
            AgentName.SOFTWARE_ARCHITECT,
            Role.ARCHITECT,
            audit,
            instruction,
            config,
            ArchitecturePlan,
            Activity("🏛️", "Designing architecture & task plan"),
        )

    def phase_red(
        self,
        task: TechnicalTask,
        contracts: list[ModuleContract],
        feedback: str,
        config: RunnableConfig,
        audit: AuditHook | None = None,
    ) -> AgentRun:
        instruction = task_brief(task, contracts)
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
        file_cache: dict[str, str],
        feedback: str,
        config: RunnableConfig,
        audit: AuditHook | None = None,
    ) -> AgentRun:
        instruction = task_brief(task, contracts)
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
