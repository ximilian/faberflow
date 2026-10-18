"""OpenRouter provider (OpenAI-compatible gateway)."""

from __future__ import annotations

from typing import Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict

from faberflow.providers.openai_compatible import OpenAICompatibleProvider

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

    def _options(self) -> OpenRouterOptions:
        assert isinstance(self.options, OpenRouterOptions)
        return self.options

    def base_url(self) -> str:
        return BASE_URL

    def headers(self) -> dict[str, str]:
        return _HEADERS

    def extra_body(self) -> dict[str, Any] | None:
        body: dict[str, Any] = {"usage": {"include": True}}
        routing = self._options().routing()
        if routing:
            body["provider"] = routing
        return body

    def structured_method(self) -> str:
        return self._options().structured_method
