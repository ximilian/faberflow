"""LLM providers: self-contained classes selected by name in the config."""

from __future__ import annotations

import threading
from types import TracebackType
from typing import TYPE_CHECKING

from faberflow.providers.base import (
    AgentEngine,
    AgentSpec,
    EngineSource,
    NoOptions,
    Provider,
    ProviderError,
)
from faberflow.providers.copilot import CopilotProvider
from faberflow.providers.openai import OpenAIProvider
from faberflow.providers.openrouter import OpenRouterProvider

if TYPE_CHECKING:
    from faberflow.config import AgentName, LLMConfig, ModelChoice

_PROVIDERS: dict[str, type[Provider]] = {
    p.name: p for p in (OpenAIProvider, OpenRouterProvider, CopilotProvider)
}
PROVIDERS: tuple[str, ...] = tuple(_PROVIDERS)
# Every provider credential name; none may reach tests or formatters.
CREDENTIAL_ENV: frozenset[str] = frozenset(
    var for p in _PROVIDERS.values() for var in p.credential_env
)


def provider_class(name: str) -> type[Provider]:
    try:
        return _PROVIDERS[name]
    except KeyError:
        raise ValueError(
            f"unsupported provider {name!r}; "
            f"expected one of {sorted(_PROVIDERS)}"
        ) from None


class EngineRegistry:
    """Builds engines lazily per resolved model choice and closes them."""

    def __init__(self, llm: LLMConfig) -> None:
        self._llm = llm
        self._providers: dict[str, Provider] = {}
        self._engines: dict[ModelChoice, AgentEngine] = {}
        self._lock = threading.Lock()

    def __enter__(self) -> EngineRegistry:
        return self

    def __exit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc: BaseException | None,
        _tb: TracebackType | None,
    ) -> None:
        self.close()

    def preflight(self) -> None:
        for name in sorted(self._llm.providers_in_use()):
            provider_class(name).preflight()

    def for_agent(self, agent: AgentName) -> AgentEngine:
        choice = self._llm.for_agent(agent)
        with self._lock:
            engine = self._engines.get(choice)
            if engine is None:
                provider = self._providers.get(choice.provider)
                if provider is None:
                    provider = provider_class(choice.provider)(self._llm)
                    self._providers[choice.provider] = provider
                engine = provider.engine(choice)
                self._engines[choice] = engine
            return engine

    def close(self) -> None:
        with self._lock:
            providers = list(self._providers.values())
            self._providers.clear()
            self._engines.clear()
        for provider in providers:
            provider.close()


__all__ = [
    "CREDENTIAL_ENV",
    "PROVIDERS",
    "AgentEngine",
    "AgentSpec",
    "EngineRegistry",
    "EngineSource",
    "NoOptions",
    "Provider",
    "ProviderError",
    "provider_class",
]
