"""LLM harness: OpenAI-compatible chat models via langchain-openai."""

from __future__ import annotations

import os

from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from faberflow.config import ConfigError, LLMConfig


def build_llm(config: LLMConfig) -> BaseChatModel:
    api_key = os.environ.get(config.api_key_env)
    if not api_key:
        raise ConfigError(
            f"environment variable {config.api_key_env} is not set "
            "(see llm.api_key_env)"
        )
    return ChatOpenAI(
        model=config.model,
        base_url=config.base_url,
        api_key=SecretStr(api_key),
        temperature=config.temperature,
        seed=config.seed,
        timeout=config.request_timeout_seconds,
        max_retries=3,
    )
