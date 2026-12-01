"""OpenRouter provider (OpenAI-compatible gateway)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict

from faberflow.providers.openai_compatible import OpenAICompatibleProvider

if TYPE_CHECKING:
    from faberflow.config import ModelChoice

BASE_URL = "https://openrouter.ai/api/v1"
_HEADERS = {"X-OpenRouter-Title": "Faberflow"}


class OpenRouterOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Route only to endpoints supporting every request parameter (e.g. seed).
    require_parameters: bool = False
    data_collection: Literal["allow", "deny"] | None = None
    zdr: bool | None = None
    # Tool calling is the most widely routable structured-output mechanism.
    structured_method: Literal[
        "function_calling", "json_schema", "json_mode"
    ] = "function_calling"

    # Anthropic models only cache when asked; others ignore or translate it.
    prompt_cache: bool = True
    # "1h" costs 2x instead of 1.25x per cache write but survives long runs.
    prompt_cache_ttl: Literal["5m", "1h"] = "5m"

    def cache_control(self) -> dict[str, str] | None:
        if not self.prompt_cache:
            return None
        control = {"type": "ephemeral"}
        if self.prompt_cache_ttl != "5m":
            control["ttl"] = self.prompt_cache_ttl
        return control

    def routing(self) -> dict[str, Any]:
        routing: dict[str, Any] = {}
        if self.require_parameters:
            routing["require_parameters"] = True
        if self.data_collection is not None:
            routing["data_collection"] = self.data_collection
        if self.zdr is not None:
            routing["zdr"] = self.zdr
        return routing


class OpenRouterProvider(OpenAICompatibleProvider):
    name: ClassVar[str] = "openrouter"
    credential_env: ClassVar[tuple[str, ...]] = ("OPENROUTER_API_KEY",)
    options_model: ClassVar[type[BaseModel]] = OpenRouterOptions
    supported_params: ClassVar[frozenset[str]] = (
        OpenAICompatibleProvider.supported_params | {"reasoning_effort"}
    )

    def _options(self) -> OpenRouterOptions:
        assert isinstance(self.options, OpenRouterOptions)
        return self.options

    def base_url(self) -> str:
        return BASE_URL

    def headers(self) -> dict[str, str]:
        return _HEADERS

    def extra_body(
        self, choice: ModelChoice | None = None
    ) -> dict[str, Any] | None:
        body: dict[str, Any] = {"usage": {"include": True}}
        routing = self._options().routing()
        if routing:
            body["provider"] = routing
        if choice is not None and choice.reasoning_effort is not None:
            body["reasoning"] = {"effort": choice.reasoning_effort}
        # Automatic caching: the breakpoint follows the growing history.
        cache_control = self.cache_control()
        if cache_control is not None:
            body["cache_control"] = cache_control
        return body

    def cache_control(self) -> dict[str, str] | None:
        return self._options().cache_control()

    def structured_method(self) -> str:
        return self._options().structured_method
