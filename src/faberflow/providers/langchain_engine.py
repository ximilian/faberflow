"""Engine for providers exposed as LangChain chat models."""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel

from faberflow.agents.runner import AgentRun, ToolCallingAgent
from faberflow.providers.base import AgentSpec


class LangChainEngine:
    def __init__(
        self,
        llm: BaseChatModel,
        structured_method: str | None = None,
        deadline_seconds: float | None = None,
        cache_control: dict[str, str] | None = None,
    ) -> None:
        self.llm = llm
        self.structured_method = structured_method
        self.deadline_seconds = deadline_seconds
        self.cache_control = cache_control

    def run[T: BaseModel](
        self,
        spec: AgentSpec,
        instruction: str,
        config: RunnableConfig,
        output_schema: type[T] | None = None,
    ) -> AgentRun[T]:
        agent = ToolCallingAgent(
            self.llm,
            name=spec.name,
            system_prompt=spec.system_prompt,
            tools=spec.tools,
            max_iterations=spec.max_iterations,
            history_tokens=spec.history_tokens,
            working_set_tokens=spec.working_set_tokens,
            audit=spec.audit,
            structured_method=self.structured_method,
            deadline_seconds=self.deadline_seconds,
            activity=spec.activity,
            budget=spec.budget,
            cache_control=self.cache_control,
        )
        return agent.run(instruction, config, output_schema)
