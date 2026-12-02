"""Shared base for providers served through an OpenAI-compatible endpoint."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

from faberflow.providers.base import AgentEngine, Provider

if TYPE_CHECKING:
    from faberflow.config import ModelChoice


class OpenAICompatibleProvider(Provider):
    supported_params: ClassVar[frozenset[str]] = frozenset(
        {"temperature", "seed", "max_tokens"}
    )

    def base_url(self) -> str | None:
        return None

    def headers(self) -> dict[str, str] | None:
        return None

    def extra_body(
        self, choice: ModelChoice | None = None
    ) -> dict[str, Any] | None:
        return None

    def cache_control(self) -> dict[str, str] | None:
        """Breakpoint marker for the stable prompt head; None sends none."""
        return None

    def structured_method(self) -> str | None:
        """None keeps the chat model's own structured-output default."""
        return None

    def engine(self, choice: ModelChoice) -> AgentEngine:
        from langchain_openai import ChatOpenAI
        from openai import Timeout

        from faberflow.providers.langchain_engine import LangChainEngine

        def make_llm() -> ChatOpenAI:
            return ChatOpenAI(
                model=choice.model,
                base_url=self.base_url(),
                api_key=self.credential(),
                default_headers=self.headers(),
                extra_body=self.extra_body(choice),
                temperature=choice.temperature,
                seed=choice.seed,
                max_completion_tokens=choice.max_tokens,
                # A bare float is hashable, so langchain-openai would hand
                # every model the same lru_cached HTTP client and closing one
                # run's model would break all the others. An httpx.Timeout is
                # not hashable, which gets each model its own client (with
                # langchain's keepalive socket options intact). openai's own
                # Timeout is used because it tracks whichever httpx flavour
                # the installed SDK is built on (httpx or httpx2).
                timeout=Timeout(self.llm.request_timeout_seconds),
                max_retries=3,
            )

        return LangChainEngine(
            llm_factory=make_llm,
            structured_method=self.structured_method(),
            deadline_seconds=self.llm.call_deadline_seconds,
            cache_control=self.cache_control(),
        )
