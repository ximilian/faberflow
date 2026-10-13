"""Pydantic models for `.faberflow/config.yaml`."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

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


def _known_language(value: str) -> str:
    if value not in LANGUAGES:
        raise ValueError(
            f"unsupported language {value!r}; "
            f"expected one of {sorted(LANGUAGES)}"
        )
    return value


def _runnable_command(value: str) -> str:
    build_command(value, [])
    return value


LanguageName = Annotated[str, AfterValidator(_known_language)]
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


class LLMConfig(_Strict):
    model: str = "gpt-4.1"
    base_url: str | None = None
    api_key_env: str = "OPENAI_API_KEY"
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    seed: int | None = 7
    request_timeout_seconds: float = Field(default=120.0, gt=0)
    max_tool_iterations: int = Field(default=25, ge=1, le=200)


class LimitsConfig(_Strict):
    max_fan_out: int = Field(default=3, ge=1, le=3)
    max_red_retries: int = Field(default=3, ge=1)
    max_green_retries: int = Field(default=5, ge=1)
    max_syntax_retries: int = Field(default=3, ge=1)
    max_reconcile_retries: int = Field(default=3, ge=1)
    traceback_token_budget: int = Field(default=1500, ge=100)
    message_window: int = Field(default=12, ge=2)
    stale_worktree_hours: float = Field(default=24.0, gt=0)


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
    git: GitConfig = Field(default_factory=GitConfig)
    sandbox: SandboxConfig = Field(default_factory=SandboxConfig)

    @model_validator(mode="after")
    def _credential_not_forwarded(self) -> FaberflowConfig:
        if self.llm.api_key_env in self.language.pass_env:
            raise ValueError(
                "language.pass_env must not include the LLM credential "
                f"({self.llm.api_key_env})"
            )
        return self


def default_config(
    language: LanguageName, project_name: str
) -> FaberflowConfig:
    driver = driver_class(language)
    return FaberflowConfig(
        project_name=project_name,
        language=LanguageConfig(
            name=language, test_command=driver.default_test_command
        ),
        sandbox=SandboxConfig(sdks=list(driver.default_sdks)),
    )


def load_config(paths: ProjectPaths) -> FaberflowConfig:
    path = paths.config_file
    if not path.is_file():
        raise ConfigError(f"{path} not found. Run `faberflow init` first.")
    return parse_config(path)


def parse_config(path: Path) -> FaberflowConfig:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {path}: {exc}") from exc
    try:
        return FaberflowConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(f"Invalid configuration in {path}:\n{exc}") from exc


def dump_config(config: FaberflowConfig) -> str:
    return yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False)
