"""GitHub Copilot provider: an SDK session runs the tool loop."""

from __future__ import annotations

import importlib.util
import threading
from typing import TYPE_CHECKING, ClassVar

from faberflow.providers.base import AgentEngine, Provider, ProviderError

if TYPE_CHECKING:
    from faberflow.config import LLMConfig, ModelChoice
    from faberflow.providers.copilot_engine import CopilotRuntime


class CopilotProvider(Provider):
    name: ClassVar[str] = "copilot"
    # Same precedence as the Copilot SDK itself.
    credential_env: ClassVar[tuple[str, ...]] = (
        "COPILOT_GITHUB_TOKEN",
        "GH_TOKEN",
        "GITHUB_TOKEN",
    )
    # The SDK exposes no sampling controls.
    supported_params: ClassVar[frozenset[str]] = frozenset()

    def __init__(self, llm: LLMConfig) -> None:
        super().__init__(llm)
        self._runtime: CopilotRuntime | None = None
        self._lock = threading.Lock()

    @classmethod
    def preflight(cls) -> None:
        if importlib.util.find_spec("copilot") is None:
            raise ProviderError(
                "provider 'copilot' needs the optional dependency "
                "(install faberflow with the `copilot` extra)"
            )
        super().preflight()

    def engine(self, choice: ModelChoice) -> AgentEngine:
        from faberflow.providers.copilot_engine import (
            CopilotEngine,
            CopilotRuntime,
        )

        with self._lock:
            if self._runtime is None:
                self._runtime = CopilotRuntime(self.credential())
            runtime = self._runtime
        return CopilotEngine(
            runtime,
            choice.model,
            self.llm.request_timeout_seconds,
            self.llm.call_deadline_seconds,
        )

    def close(self) -> None:
        with self._lock:
            runtime, self._runtime = self._runtime, None
        if runtime is not None:
            runtime.close()
