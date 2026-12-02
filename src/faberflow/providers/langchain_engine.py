"""Engine for providers exposed as LangChain chat models."""

from __future__ import annotations

from collections.abc import Callable

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel

from faberflow.agents.runner import (
    AgentRun,
    ToolCallingAgent,
    close_model_http,
)
from faberflow.providers.base import AgentSpec


class LangChainEngine:
    def __init__(
        self,
        llm: BaseChatModel | None = None,
        structured_method: str | None = None,
        deadline_seconds: float | None = None,
        cache_control: dict[str, str] | None = None,
        llm_factory: Callable[[], BaseChatModel] | None = None,
    ) -> None:
        if (llm is None) == (llm_factory is None):
            raise ValueError("pass exactly one of llm or llm_factory")
        self._llm = llm
        # A factory gives every run its own HTTP client, so aborting one
        # run's call at its deadline cannot break the runs beside it.
        self.llm_factory = llm_factory
        self.structured_method = structured_method
        self.deadline_seconds = deadline_seconds
        self.cache_control = cache_control

    @property
    def llm(self) -> BaseChatModel:
        """The configured model, for inspection; runs never share it."""
        if self._llm is None:
            assert self.llm_factory is not None
            self._llm = self.llm_factory()
        return self._llm

    def run[T: BaseModel](
        self,
        spec: AgentSpec,
        instruction: str,
        config: RunnableConfig,
        output_schema: type[T] | None = None,
    ) -> AgentRun[T]:
        llm = self.llm_factory() if self.llm_factory else self.llm
        try:
            return self._run(llm, spec, instruction, config, output_schema)
        finally:
            if self.llm_factory:
                close_model_http(llm)

    def _run[T: BaseModel](
        self,
        llm: BaseChatModel,
        spec: AgentSpec,
        instruction: str,
        config: RunnableConfig,
        output_schema: type[T] | None,
    ) -> AgentRun[T]:
        agent = ToolCallingAgent(
            llm,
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
