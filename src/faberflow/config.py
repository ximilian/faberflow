"""Pydantic models for `.faberflow/config.yaml`."""

from __future__ import annotations

import warnings
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    model_validator,
)

from faberflow.drivers import (
    DEFAULT_LANGUAGE,
    LANGUAGES,
    PythonDriver,
    driver_class,
)
from faberflow.harness import build_command
from faberflow.paths import ProjectPaths
from faberflow.providers import CREDENTIAL_ENV, PROVIDERS, provider_class
from faberflow.sanitize import (
    DEFAULT_HISTORY_TOKENS,
    DEFAULT_WORKING_SET_TOKENS,
)


def _known_language(value: str) -> str:
    if value not in LANGUAGES:
        raise ValueError(
            f"unsupported language {value!r}; "
            f"expected one of {sorted(LANGUAGES)}"
        )
    return value


def _known_provider(value: str) -> str:
    if value not in PROVIDERS:
        raise ValueError(
            f"unsupported provider {value!r}; "
            f"expected one of {sorted(PROVIDERS)}"
        )
    return value


def _runnable_command(value: str) -> str:
    build_command(value, [])
    return value


LanguageName = Annotated[str, AfterValidator(_known_language)]
ProviderName = Annotated[str, AfterValidator(_known_provider)]
TestCommand = Annotated[str, AfterValidator(_runnable_command)]


class ConfigError(RuntimeError):
    pass


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LanguageConfig(_Strict):
    name: LanguageName = DEFAULT_LANGUAGE
    # `{targets}` expands to the test files/packages under test; omit it to
    # always run the full suite.
    test_command: TestCommand = PythonDriver.default_test_command
    formatter: list[str] | None = Field(
        default=None,
        description="Override formatter argv (reads stdin, writes stdout).",
    )
    test_timeout_seconds: int = Field(default=600, ge=1)
    max_output_bytes: int = Field(default=2 * 1024 * 1024, ge=1024)
    pass_env: list[
        Annotated[str, StringConstraints(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")]
    ] = Field(
        default_factory=list,
        description="Extra environment variables forwarded to tests and "
        "formatters (provider credentials are never forwarded).",
    )


class AgentName(StrEnum):
    BUSINESS_ANALYST = "business_analyst"
    SOFTWARE_ARCHITECT = "software_architect"
    TEST_PLANNER = "test_planner"
    BUILDER = "builder"
    RECONCILIATION = "reconciliation"
    TECHNICAL_WRITER = "technical_writer"
    TASK_REVIEW = "task_review"


class RecoveryConfig(_Strict):
    """Bounds for the independent review of a finished task."""

    max_reviews: int = Field(default=2, ge=1, le=6)
    review_max_active_seconds: float = Field(default=90.0, gt=0)
    review_max_tool_calls: int = Field(default=8, ge=1, le=50)
    review_max_turns: int = Field(default=8, ge=1, le=50)


ReasoningEffort = Literal["minimal", "low", "medium", "high"]


class ModelChoice(BaseModel):
    """Provider and model for one agent; the model name is provider-native."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    provider: ProviderName
    model: str = Field(min_length=1)
    # None keeps the provider's own default.
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    seed: int | None = None
    max_tokens: int | None = Field(default=None, ge=1)
    reasoning_effort: ReasoningEffort | None = None

    @model_validator(mode="after")
    def _params_supported(self) -> ModelChoice:
        supported = provider_class(self.provider).supported_params
        for param in ("temperature", "seed", "max_tokens", "reasoning_effort"):
            if getattr(self, param) is not None and param not in supported:
                raise ValueError(
                    f"provider {self.provider!r} does not support {param}"
                )
        return self


class AgentOverride(_Strict):
    provider: ProviderName | None = None
    model: str | None = Field(default=None, min_length=1)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    seed: int | None = None
    max_tokens: int | None = Field(default=None, ge=1)
    reasoning_effort: ReasoningEffort | None = None


def _default_choice() -> ModelChoice:
    return ModelChoice(
        provider="openai", model="gpt-4.1", temperature=0.0, seed=7
    )


class LLMConfig(_Strict):
    default: ModelChoice = Field(default_factory=_default_choice)
    agents: dict[AgentName, AgentOverride] = Field(default_factory=dict)
    # Non-secret per-provider options; credentials come from the environment.
    options: dict[ProviderName, dict[str, Any]] = Field(default_factory=dict)
    show_usage: bool = True
    request_timeout_seconds: float = Field(default=120.0, gt=0)
    # Wall-clock cap per model call; HTTP timeouts reset on every received byte.
    call_deadline_seconds: float = Field(default=900.0, gt=0)
    max_tool_iterations: int = Field(default=25, ge=1, le=200)

    def for_agent(self, agent: AgentName) -> ModelChoice:
        override = self.agents.get(agent)
        if override is None:
            return self.default
        provider = override.provider or self.default.provider
        # A different provider inherits nothing: model names and params differ.
        merged = (
            self.default.model_dump()
            if provider == self.default.provider
            else {}
        )
        merged.update(override.model_dump(exclude_none=True))
        merged["provider"] = provider
        return ModelChoice.model_validate(merged)

    def providers_in_use(self) -> set[str]:
        return {self.default.provider} | {
            self.for_agent(agent).provider for agent in self.agents
        }

    def options_for(self, provider: str) -> BaseModel:
        return provider_class(provider).options_model.model_validate(
            self.options.get(provider, {})
        )

    @model_validator(mode="after")
    def _consistent(self) -> LLMConfig:
        for name in self.options:
            try:
                self.options_for(name)
            except ValidationError as exc:
                raise ValueError(f"llm.options.{name}: {exc}") from exc
        for agent, override in self.agents.items():
            changed = override.provider not in (None, self.default.provider)
            if changed and override.model is None:
                raise ValueError(
                    f"llm.agents.{agent}: a different provider needs a model"
                )
            try:
                self.for_agent(agent)
            except ValidationError as exc:
                raise ValueError(f"llm.agents.{agent}: {exc}") from exc
        return self


class LimitsConfig(_Strict):
    max_fan_out: int = Field(default=3, ge=1, le=3)
    # Builds that the deterministic checks or the reviewer may send back.
    max_build_retries: int = Field(default=3, ge=1)
    max_reconcile_retries: int = Field(default=3, ge=1)
    max_coding_tool_calls: int = Field(default=60, ge=1, le=500)
    # The builder owns a whole task (tests, code, refactor) in one run, so it
    # gets its own, larger ceilings than the single-purpose coding agents.
    max_build_iterations: int = Field(default=80, ge=1, le=400)
    max_build_tool_calls: int = Field(default=150, ge=1, le=1000)
    max_build_active_seconds: float = Field(default=1500.0, gt=0)
    max_investigation_calls: int = Field(default=12, ge=1, le=200)
    investigation_warn_at: int = Field(default=8, ge=1, le=200)
    max_coding_active_seconds: float = Field(default=300.0, gt=0)
    # The architect only reads, so its exploration is capped separately.
    max_planning_investigation_calls: int = Field(default=40, ge=1, le=200)
    planning_investigation_warn_at: int = Field(default=24, ge=1, le=200)
    max_planning_active_seconds: float = Field(default=900.0, gt=0)
    traceback_token_budget: int = Field(default=1500, ge=100)
    # Agent context per model call (LangChain providers; Copilot's SDK manages
    # its own): recent history, and the latest copy of files read or edited.
    history_tokens: int = Field(default=DEFAULT_HISTORY_TOKENS, ge=1000)
    working_set_tokens: int = Field(default=DEFAULT_WORKING_SET_TOKENS, ge=1000)
    # The architect reads most of the repository before planning; a view that
    # evicts files makes it re-read them until its turns run out.
    planning_working_set_tokens: int = Field(default=48_000, ge=1000)
    stale_worktree_hours: float = Field(default=24.0, gt=0)

    @model_validator(mode="after")
    def _valid_investigation_bounds(self) -> LimitsConfig:
        if self.investigation_warn_at > self.max_investigation_calls:
            raise ValueError(
                "limits.investigation_warn_at must not exceed "
                "limits.max_investigation_calls"
            )
        if (
            self.planning_investigation_warn_at
            > self.max_planning_investigation_calls
        ):
            raise ValueError(
                "limits.planning_investigation_warn_at must not exceed "
                "limits.max_planning_investigation_calls"
            )
        return self


_REF = r"^[A-Za-z0-9][A-Za-z0-9_-]*(?:[./][A-Za-z0-9][A-Za-z0-9_-]*)*$"


class GitConfig(_Strict):
    base_branch: str = Field(default="main", pattern=_REF)
    branch_prefix: str = Field(default="faberflow", pattern=_REF)


class MountSpec(_Strict):
    plug: str = Field(description="Mount plug as `<sdk>:<plug>`.")
    source: str


class SandboxConfig(_Strict):
    name: str = Field(default="faberflow", pattern=r"^[a-z0-9][a-z0-9-]{0,62}$")
    base: str = "ubuntu@26.04"
    sdks: list[str] = Field(default_factory=lambda: ["uv"])
    apt_packages: list[
        Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9.+-]*$")]
    ] = Field(default_factory=lambda: ["git", "ripgrep"])
    mounts: list[MountSpec] = Field(default_factory=list)


class FaberflowConfig(_Strict):
    version: Literal[1] = 1
    project_name: str = "project"
    language: LanguageConfig = Field(default_factory=LanguageConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    limits: LimitsConfig = Field(default_factory=LimitsConfig)
    recovery: RecoveryConfig = Field(default_factory=RecoveryConfig)
    git: GitConfig = Field(default_factory=GitConfig)
    sandbox: SandboxConfig = Field(default_factory=SandboxConfig)

    @model_validator(mode="after")
    def _credential_not_forwarded(self) -> FaberflowConfig:
        leaked = sorted(set(self.language.pass_env) & CREDENTIAL_ENV)
        if leaked:
            raise ValueError(
                "language.pass_env must not include LLM credentials "
                f"({', '.join(leaked)})"
            )
        return self


def default_config(
    language: LanguageName, project_name: str
) -> FaberflowConfig:
    driver = driver_class(language)
    return FaberflowConfig(
        project_name=project_name,
        language=LanguageConfig(
            name=language,
            test_command=driver.default_test_command,
            test_timeout_seconds=driver.default_test_timeout,
        ),
        sandbox=SandboxConfig(
            sdks=list(driver.default_sdks),
            apt_packages=[
                *SandboxConfig().apt_packages,
                *driver.default_apt_packages,
            ],
        ),
    )


def load_config(paths: ProjectPaths) -> FaberflowConfig:
    path = paths.config_file
    if not path.is_file():
        raise ConfigError(f"{path} not found. Run `faberflow init` first.")
    return parse_config(path)


# Keys of the retired red/green pipeline. Strict validation would reject them,
# so a config written for it is migrated (with a warning) instead of breaking.
# TODO: remove one release after the single-builder pipeline ships.
_LEGACY_AGENTS = {
    "phase_green": "builder",
    "phase_red": "builder",
    "amendment_review": "task_review",
}
_DROPPED_AGENTS = ("syntax_recovery", "phase_refactor")
_DROPPED_LIMITS = ("max_red_retries", "max_green_retries", "max_syntax_retries")
_DROPPED_RECOVERY = ("max_amendment_reviews", "amendment_approval")


def migrate_legacy_config(
    raw: dict[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    """Map retired config keys to their single-builder equivalents."""
    notes: list[str] = []
    llm = raw.get("llm")
    agents = llm.get("agents") if isinstance(llm, dict) else None
    if isinstance(agents, dict):
        for old, new in _LEGACY_AGENTS.items():
            if old not in agents:
                continue
            override = agents.pop(old)
            if new in agents:
                notes.append(f"llm.agents.{old} ignored: {new} is set")
            else:
                agents[new] = override
                notes.append(f"llm.agents.{old} is now llm.agents.{new}")
        for old in _DROPPED_AGENTS:
            if old in agents:
                del agents[old]
                notes.append(f"llm.agents.{old} removed: the builder does it")
    for section, names in (
        ("limits", _DROPPED_LIMITS),
        ("recovery", _DROPPED_RECOVERY),
    ):
        values = raw.get(section)
        if not isinstance(values, dict):
            continue
        for name in names:
            if name in values:
                del values[name]
                notes.append(f"{section}.{name} removed: no longer used")
        if not values:
            del raw[section]
    return raw, notes


def parse_config(path: Path) -> FaberflowConfig:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {path}: {exc}") from exc
    if isinstance(raw, dict):
        raw, notes = migrate_legacy_config(raw)
        for note in notes:
            warnings.warn(f"{path}: {note}", FutureWarning, stacklevel=2)
    try:
        return FaberflowConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(f"Invalid configuration in {path}:\n{exc}") from exc


def dump_config(config: FaberflowConfig) -> str:
    return yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False)
