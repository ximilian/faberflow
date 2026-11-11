"""Provider contract: credentials, options and a generic agent engine."""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Protocol

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from pydantic import BaseModel, ConfigDict, SecretStr

from faberflow.audit import Activity, AuditHook
from faberflow.sanitize import (
    DEFAULT_HISTORY_TOKENS,
    DEFAULT_WORKING_SET_TOKENS,
)

if TYPE_CHECKING:
    from faberflow.agents.budget import ExecutionBudget
    from faberflow.agents.runner import AgentRun
    from faberflow.config import AgentName, LLMConfig, ModelChoice


class ProviderError(RuntimeError):
    """A provider cannot be used (missing credential or dependency)."""


class NoOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")


_DEFAULT_AGENT_ACTIVITY = Activity("🤖")


@dataclass(frozen=True)
class AgentSpec:
    name: str
    system_prompt: str
    tools: Sequence[BaseTool]
    max_iterations: int
    history_tokens: int = DEFAULT_HISTORY_TOKENS
    working_set_tokens: int = DEFAULT_WORKING_SET_TOKENS
    audit: AuditHook | None = None
    activity: Activity = _DEFAULT_AGENT_ACTIVITY
    budget: ExecutionBudget | None = None


class AgentEngine(Protocol):
    def run[T: BaseModel](
        self,
        spec: AgentSpec,
        instruction: str,
        config: RunnableConfig,
        output_schema: type[T] | None = None,
    ) -> AgentRun[T]: ...


class EngineSource(Protocol):
    def for_agent(self, agent: AgentName) -> AgentEngine: ...


class Provider(ABC):
    name: ClassVar[str]
    # Fixed names, first one set wins; credentials never come from config.
    credential_env: ClassVar[tuple[str, ...]]
    supported_params: ClassVar[frozenset[str]]
    options_model: ClassVar[type[BaseModel]] = NoOptions

    def __init__(self, llm: LLMConfig) -> None:
        self.llm = llm
        self.options = llm.options_for(self.name)

    @classmethod
    def credential(cls) -> SecretStr:
        for var in cls.credential_env:
            value = os.environ.get(var)
            if value:
                return SecretStr(value)
        raise ProviderError(
            f"provider {cls.name!r} needs one of the environment variables: "
            + ", ".join(cls.credential_env)
        )

    @classmethod
    def preflight(cls) -> None:
        """Fail early, before any agent runs."""
        cls.credential()

    @abstractmethod
    def engine(self, choice: ModelChoice) -> AgentEngine: ...

    def close(self) -> None:
        """Release resources shared by this provider's engines."""
        return None
