from __future__ import annotations

from pathlib import Path

import pytest

from faberflow.config import (
    AgentName,
    ConfigError,
    FaberflowConfig,
    LLMConfig,
    default_config,
    dump_config,
    parse_config,
)
from faberflow.paths import (
    InvalidIdentifierError,
    ProjectPaths,
    integration_branch,
    parse_task_thread_id,
    repair_branch,
    task_branch,
    task_thread_id,
    validate_identifier,
)
from faberflow.state import (
    ArchitecturePlan,
    ModuleContract,
    SymbolStub,
    TechnicalTask,
)


@pytest.mark.parametrize("value", ["proj-alpha-001", "a", "T_1"])
def test_valid_identifiers(value: str) -> None:
    assert validate_identifier(value) == value


@pytest.mark.parametrize(
    "value", ["", "../x", "a/b", "-lead", "a:b", "x" * 65, "a b", "a%b"]
)
def test_invalid_identifiers(value: str) -> None:
    with pytest.raises(InvalidIdentifierError):
        validate_identifier(value)


def test_thread_ids_roundtrip() -> None:
    thread = task_thread_id("proj-alpha-001", "t1")
    assert thread == "proj-alpha-001:task:t1"
    assert parse_task_thread_id(thread) == ("proj-alpha-001", "t1")
    assert parse_task_thread_id("proj-alpha-001") is None


@pytest.mark.parametrize(
    "body",
    [
        "recovery:\n  test_defects: diagnose_only\n",
        "recovery:\n  max_review_calls: 3\n",
        "llm:\n  agents:\n    failure_review: {model: m}\n",
    ],
)
def test_retired_config_keys_are_rejected(tmp_path: Path, body: str) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("version: 1\n" + body)
    with pytest.raises(ConfigError):
        parse_config(path)


LEGACY_CONFIG = """\
version: 1
llm:
  agents:
    phase_red: {model: m-red}
    phase_green: {model: m-green}
    syntax_recovery: {model: m-small}
    phase_refactor: {model: m-small}
    amendment_review: {model: m-review}
limits:
  max_red_retries: 3
  max_green_retries: 5
  max_syntax_retries: 3
  max_reconcile_retries: 4
recovery:
  amendment_approval: human
  max_amendment_reviews: 3
  review_max_turns: 5
"""


def test_a_config_for_the_red_green_pipeline_is_migrated_with_warnings(
    tmp_path: Path,
) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(LEGACY_CONFIG)
    with pytest.warns(FutureWarning) as caught:
        config = parse_config(path)

    # The green turn's model becomes the builder's; the red turn's is ignored.
    assert config.llm.for_agent(AgentName.BUILDER).model == "m-green"
    assert config.llm.for_agent(AgentName.TASK_REVIEW).model == "m-review"
    assert set(config.llm.agents) == {AgentName.BUILDER, AgentName.TASK_REVIEW}
    # Limits that still exist keep their values; the rest fall back to defaults.
    assert config.limits.max_reconcile_retries == 4
    assert config.limits.max_build_retries == 3
    assert config.recovery.review_max_turns == 5
    assert config.recovery.max_reviews == 2
    text = "\n".join(str(w.message) for w in caught)
    for note in (
        "llm.agents.phase_green is now llm.agents.builder",
        "llm.agents.phase_red ignored: builder is set",
        "llm.agents.syntax_recovery removed",
        "llm.agents.phase_refactor removed",
        "llm.agents.amendment_review is now llm.agents.task_review",
        "limits.max_red_retries removed",
        "recovery.max_amendment_reviews removed",
    ):
        assert note in text


def test_a_current_config_raises_no_migration_warning(tmp_path: Path) -> None:
    import warnings

    path = tmp_path / "config.yaml"
    path.write_text(dump_config(default_config("python", "demo")))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        parse_config(path)


def test_the_builder_limits_are_larger_than_the_single_purpose_ones() -> None:
    limits = FaberflowConfig().limits
    assert limits.max_build_tool_calls > limits.max_coding_tool_calls
    assert limits.max_build_active_seconds > limits.max_coding_active_seconds
    assert (
        limits.max_build_iterations > FaberflowConfig().llm.max_tool_iterations
    )


@pytest.mark.parametrize(
    "body",
    [
        "limits:\n  max_red_retries: 3\n",
        "recovery:\n  amendment_approval: human\n",
    ],
)
def test_retired_keys_are_not_fields_any_more(body: str) -> None:
    import yaml

    with pytest.raises(ValueError):
        FaberflowConfig.model_validate(yaml.safe_load(body))


def test_branch_names() -> None:
    assert task_branch("s1", "t1") == "faberflow/s1/tasks/t1"
    assert repair_branch("s1", "t1") == "faberflow/s1/repair/t1"
    assert repair_branch("s1", "t1", "ff") == "ff/s1/repair/t1"
    assert integration_branch("s1", "ff") == "ff/s1/integration"
    # A task called `integration` must not collide with the integration branch.
    assert task_branch("s1", "integration") != integration_branch("s1")
    assert repair_branch("s1", "t1") != task_branch("s1", "t1")


def test_project_paths_layout(tmp_path: Path) -> None:
    paths = ProjectPaths(tmp_path)
    assert paths.state_db == tmp_path / ".faberflow" / "state.db"
    assert (
        paths.task_worktree("s", "t")
        == tmp_path / ".faberflow" / "worktrees" / "s" / "t"
    )
    assert (
        paths.repair_worktree("s", "t")
        == tmp_path / ".faberflow" / "worktrees" / "s" / "_repair_t"
    )
    assert paths.session_logs("s") == tmp_path / ".faberflow" / "logs" / "s"
    with pytest.raises(InvalidIdentifierError):
        paths.task_worktree("s", "../../etc")
    with pytest.raises(InvalidIdentifierError):
        paths.repair_worktree("s", "../../etc")


def test_discover_walks_up(tmp_path: Path) -> None:
    (tmp_path / ".faberflow").mkdir()
    nested = tmp_path / "a" / "b"
    nested.mkdir(parents=True)
    assert ProjectPaths.discover(nested).root == tmp_path


def test_current_session_roundtrip(tmp_path: Path) -> None:
    paths = ProjectPaths(tmp_path)
    assert paths.read_current_session() is None
    paths.write_current_session("s-1")
    assert paths.read_current_session() == "s-1"


def test_config_roundtrip(tmp_path: Path) -> None:
    config = default_config("go", "demo")
    assert config.llm.show_usage is True
    path = tmp_path / "config.yaml"
    path.write_text(dump_config(config))
    loaded = parse_config(path)
    assert loaded == config
    assert loaded.language.name == "go"
    assert loaded.limits.max_fan_out == 3
    assert loaded.limits.traceback_token_budget == 1500
    assert loaded.llm.show_usage is True

    disabled = FaberflowConfig.model_validate({"llm": {"show_usage": False}})
    assert disabled.llm.show_usage is False


def test_config_rejects_fan_out_above_three() -> None:
    with pytest.raises(ValueError):
        FaberflowConfig.model_validate({"limits": {"max_fan_out": 4}})


def _llm(**raw: object) -> LLMConfig:
    return LLMConfig.model_validate(raw)


def test_llm_default_and_per_agent_resolution() -> None:
    llm = _llm(
        default={
            "provider": "openrouter",
            "model": "anthropic/claude-sonnet-4.5",
            "temperature": 0.2,
            "seed": 5,
            "max_tokens": 16384,
        },
        agents={
            # Same provider: unset fields are inherited from the default.
            "builder": {"model": "openai/gpt-5"},
            # Other provider: nothing is inherited.
            "software_architect": {"provider": "copilot", "model": "gpt-5"},
        },
    )
    default = llm.for_agent(AgentName.TASK_REVIEW)
    assert default == llm.default
    builder = llm.for_agent(AgentName.BUILDER)
    assert (builder.provider, builder.model) == ("openrouter", "openai/gpt-5")
    assert (builder.temperature, builder.seed, builder.max_tokens) == (
        0.2,
        5,
        16384,
    )
    architect = llm.for_agent(AgentName.SOFTWARE_ARCHITECT)
    assert (
        architect.provider,
        architect.temperature,
        architect.seed,
        architect.max_tokens,
    ) == (
        "copilot",
        None,
        None,
        None,
    )
    assert llm.providers_in_use() == {"openrouter", "copilot"}


@pytest.mark.parametrize(
    ("raw", "match"),
    [
        (
            {"agents": {"builder": {"provider": "copilot"}}},
            "needs a model",
        ),
        (
            {"default": {"provider": "copilot", "model": "m", "seed": 1}},
            "does not support seed",
        ),
        (
            {
                "default": {
                    "provider": "copilot",
                    "model": "m",
                    "max_tokens": 4096,
                }
            },
            "does not support max_tokens",
        ),
        (
            {
                "agents": {
                    "builder": {
                        "provider": "copilot",
                        "model": "m",
                        "temperature": 0.1,
                    }
                }
            },
            "does not support temperature",
        ),
        ({"default": {"provider": "azure", "model": "m"}}, "unsupported"),
        ({"agents": {"not_an_agent": {"model": "m"}}}, "not_an_agent"),
        ({"options": {"openrouter": {"typo": True}}}, "llm.options.openrouter"),
        ({"api_key_env": "OPENAI_API_KEY"}, "api_key_env"),
    ],
    ids=[
        "provider-without-model",
        "default-unsupported-param",
        "default-unsupported-max-tokens",
        "override-unsupported-param",
        "unknown-provider",
        "unknown-agent",
        "unknown-option",
        "key-env-in-config",
    ],
)
def test_llm_config_rejects_invalid(raw: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _llm(**raw)


@pytest.mark.parametrize(
    "var",
    ["OPENAI_API_KEY", "OPENROUTER_API_KEY", "GITHUB_TOKEN", "GH_TOKEN"],
)
def test_config_never_forwards_any_provider_credential(var: str) -> None:
    with pytest.raises(ValueError, match=var):
        FaberflowConfig.model_validate({"language": {"pass_env": [var]}})


@pytest.mark.parametrize("command", ["", "{targets}", "pytest 'open"])
def test_config_rejects_unusable_test_command(command: str) -> None:
    with pytest.raises(ValueError, match="test_command"):
        FaberflowConfig.model_validate({"language": {"test_command": command}})


@pytest.mark.parametrize(
    ("content", "match"),
    [
        ("language: {name: rust}\n", "Invalid configuration"),
        ("::: not yaml :::\n  - [", "Invalid YAML"),
    ],
    ids=["bad-value", "bad-yaml"],
)
def test_config_errors_are_friendly(
    tmp_path: Path, content: str, match: str
) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(content)
    with pytest.raises(ConfigError, match=match):
        parse_config(path)


@pytest.mark.parametrize(
    "bad",
    ["/etc/passwd", "../x.py", ".git/config"],
    ids=["absolute", "traversal", "dotgit"],
)
def test_technical_task_rejects_unsafe_paths(bad: str) -> None:
    with pytest.raises(ValueError):
        TechnicalTask(
            task_id="t1",
            title="x",
            description="y",
            mutates_modules=[bad],
            test_files=["t.py"],
        )


def test_technical_task_normalizes_paths() -> None:
    task = TechnicalTask(
        task_id="t1",
        title="x",
        description="y",
        mutates_modules=["./pkg/a.py", "pkg/a.py"],
        test_files=["tests/t.py"],
    )
    assert task.mutates_modules == ["pkg/a.py"]
    assert task.locked_paths == {"pkg/a.py", "tests/t.py"}


def test_plan_rejects_duplicate_task_ids() -> None:
    task = TechnicalTask(
        task_id="t1",
        title="x",
        description="y",
        mutates_modules=["a.py"],
        test_files=["t.py"],
    )
    with pytest.raises(ValueError, match="duplicate"):
        ArchitecturePlan(overview="o", tasks=[task, task])


def test_contract_validation() -> None:
    stub = SymbolStub(symbol="a", code="def a(): ...")
    with pytest.raises(ValueError, match="relative"):
        ModuleContract(module_path="../a.py", symbols=[stub])
    with pytest.raises(ValueError, match="duplicate symbols"):
        ModuleContract(module_path="a.py", symbols=[stub, stub])
    with pytest.raises(ValueError, match="identifiers"):
        ModuleContract(module_path="a.py", exports=["a-b"], symbols=[stub])
    assert ModuleContract(module_path="a.py").symbols == []
    task = TechnicalTask(
        task_id="t1",
        title="x",
        description="y",
        mutates_modules=["a.py"],
        test_files=["t.py"],
    )
    one = ModuleContract(module_path="a.py", symbols=[stub])
    with pytest.raises(ValueError, match="one contract per module"):
        ArchitecturePlan(overview="o", contracts=[one, one], tasks=[task])


def test_planning_limits_default_above_the_coding_ones() -> None:
    limits = FaberflowConfig().limits
    assert limits.planning_working_set_tokens > limits.working_set_tokens
    assert (
        limits.planning_investigation_warn_at
        <= limits.max_planning_investigation_calls
    )


def test_planning_warning_must_not_exceed_the_planning_cap(
    tmp_path: Path,
) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        "limits:\n"
        "  max_planning_investigation_calls: 5\n"
        "  planning_investigation_warn_at: 6\n"
    )
    with pytest.raises(ConfigError, match="planning_investigation_warn_at"):
        parse_config(path)
