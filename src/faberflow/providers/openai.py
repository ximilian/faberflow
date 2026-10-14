"""OpenAI (or any OpenAI-compatible endpoint) provider."""

from __future__ import annotations

from typing import ClassVar

from pydantic import BaseModel, ConfigDict

from faberflow.providers.openai_compatible import OpenAICompatibleProvider


class OpenAIOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    base_url: str | None = None


class OpenAIProvider(OpenAICompatibleProvider):
    name: ClassVar[str] = "openai"
    credential_env: ClassVar[tuple[str, ...]] = ("OPENAI_API_KEY",)
    options_model: ClassVar[type[BaseModel]] = OpenAIOptions

    def base_url(self) -> str | None:
        assert isinstance(self.options, OpenAIOptions)
        return self.options.base_url
