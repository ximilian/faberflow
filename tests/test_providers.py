from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from copilot import ToolInvocation
from copilot.session_events import (
    AssistantMessageData,
    AssistantUsageCopilotUsage,
    AssistantUsageData,
)
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from faberflow.agents import ExecutionBudget, StructuredOutputError
from faberflow.agents.runner import LLMDeadlineError
from faberflow.config import AgentName, LLMConfig
from faberflow.harness import BuilderTestPaused
from faberflow.providers import EngineRegistry
from faberflow.providers.base import AgentSpec
from faberflow.providers.copilot_engine import CopilotEngine
from faberflow.providers.langchain_engine import LangChainEngine
from faberflow.providers.openrouter import BASE_URL
from faberflow.providers.schema import strict_schema
from faberflow.sanitize import RECEIPT_KEY
from faberflow.state import AgentStopCause, ArchitecturePlan, RunOutcome
from faberflow.tools import RUN_TESTS_KEY, Role, tools_for
from tests.conftest import AgentReport


def test_openrouter_provider_configures_gateway(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    config = LLMConfig.model_validate(
        {
            "default": {
                "provider": "openrouter",
                "model": "anthropic/claude-sonnet-4.5",
                "seed": 2,
                "max_tokens": 16384,
            },
            "options": {
                "openrouter": {
                    "require_parameters": True,
                    "data_collection": "deny",
                }
            },
        }
    )
    with EngineRegistry(config) as registry:
        engine = registry.for_agent(AgentName.BUILDER)
    assert isinstance(engine, LangChainEngine)
    llm: Any = engine.llm
    assert llm.model_name == "anthropic/claude-sonnet-4.5"
    assert llm.openai_api_base == BASE_URL
    assert llm.default_headers == {"X-OpenRouter-Title": "Faberflow"}
    assert llm.extra_body == {
        "usage": {"include": True},
        "provider": {"require_parameters": True, "data_collection": "deny"},
        "cache_control": {"type": "ephemeral"},
    }
    assert llm.seed == 2
    assert llm.max_tokens == 16384
    assert engine.structured_method == "function_calling"


def test_openrouter_without_options_sends_no_routing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    config = LLMConfig.model_validate(
        {"default": {"provider": "openrouter", "model": "a/b"}}
    )
    with EngineRegistry(config) as registry:
        engine = registry.for_agent(AgentName.BUILDER)
    assert isinstance(engine, LangChainEngine)
    assert engine.llm.extra_body == {  # type: ignore[attr-defined]
        "usage": {"include": True},
        "cache_control": {"type": "ephemeral"},
    }


def test_openrouter_passes_reasoning_effort(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    config = LLMConfig.model_validate(
        {
            "default": {"provider": "openrouter", "model": "a/b"},
            "agents": {"builder": {"reasoning_effort": "low"}},
        }
    )
    with EngineRegistry(config) as registry:
        engine = registry.for_agent(AgentName.BUILDER)
    assert isinstance(engine, LangChainEngine)
    assert engine.llm.extra_body == {  # type: ignore[attr-defined]
        "usage": {"include": True},
        "reasoning": {"effort": "low"},
        "cache_control": {"type": "ephemeral"},
    }


def test_openrouter_prompt_cache_can_be_disabled_or_extended(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")

    def engine_for(options: dict[str, Any]) -> LangChainEngine:
        config = LLMConfig.model_validate(
            {
                "default": {"provider": "openrouter", "model": "a/b"},
                "options": {"openrouter": options},
            }
        )
        with EngineRegistry(config) as registry:
            engine = registry.for_agent(AgentName.BUILDER)
        assert isinstance(engine, LangChainEngine)
        return engine

    off = engine_for({"prompt_cache": False})
    assert off.llm.extra_body == {"usage": {"include": True}}  # type: ignore[attr-defined]
    assert off.cache_control is None
    hour = engine_for({"prompt_cache_ttl": "1h"})
    expected = {"type": "ephemeral", "ttl": "1h"}
    assert hour.llm.extra_body["cache_control"] == expected  # type: ignore[attr-defined]
    assert hour.cache_control == expected


def test_openai_provider_sends_no_cache_control(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    config = LLMConfig.model_validate(
        {"default": {"provider": "openai", "model": "gpt-4.1"}}
    )
    with EngineRegistry(config) as registry:
        engine = registry.for_agent(AgentName.BUILDER)
    assert isinstance(engine, LangChainEngine)
    assert engine.cache_control is None


def test_reasoning_effort_is_rejected_by_other_providers() -> None:
    with pytest.raises(ValueError, match="does not support reasoning_effort"):
        LLMConfig.model_validate(
            {
                "default": {
                    "provider": "openai",
                    "model": "gpt-4.1",
                    "reasoning_effort": "low",
                }
            }
        )


# ------------------------------------------------------------- Copilot


def _reply(content: str) -> SimpleNamespace:
    return SimpleNamespace(
        data=AssistantMessageData(content=content, message_id="m")
    )


class FakeSession:
    def __init__(self, kwargs: dict[str, Any], script: Any) -> None:
        self.kwargs = kwargs
        self.script = script
        self.prompts: list[str] = []
        self.schemas: list[dict | None] = []
        self.timeouts: list[float] = []
        self.handlers: list[Any] = []
        self.aborted = False

    async def abort(self) -> None:
        self.aborted = True

    async def __aenter__(self) -> FakeSession:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        return None

    def on(self, handler: Any) -> Any:
        self.handlers.append(handler)
        return lambda: None

    def emit(self, content: str, tool_requests: list | None = None) -> None:
        data = AssistantMessageData(
            content=content, message_id="m", tool_requests=tool_requests
        )
        for handler in self.handlers:
            handler(SimpleNamespace(agent_id=None, data=data))

    def emit_usage(
        self,
        *,
        input_tokens: int = 100,
        output_tokens: int = 20,
        cache_read_tokens: int | None = None,
        cost: float | None = 1.0,
        nano_aiu: float | None = None,
    ) -> None:
        data = AssistantUsageData(
            model="gpt-5",
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_tokens=cache_read_tokens,
            cost=cost,
            copilot_usage=(
                AssistantUsageCopilotUsage(total_nano_aiu=nano_aiu)
                if nano_aiu is not None
                else None
            ),
        )
        for handler in self.handlers:
            handler(SimpleNamespace(agent_id=None, data=data))

    async def call(self, name: str, **arguments: Any) -> Any:
        tool = {t.name: t for t in self.kwargs["tools"]}[name]
        return await tool.handler(
            ToolInvocation(
                tool_call_id=f"call-{len(self.prompts)}-{name}",
                tool_name=name,
                arguments=arguments,
            )
        )

    async def send_and_wait(
        self,
        prompt: str,
        *,
        timeout: float,
        response_schema: dict | None = None,
    ) -> Any:
        self.prompts.append(prompt)
        self.schemas.append(response_schema)
        self.timeouts.append(timeout)
        return await self.script(self, len(self.prompts))


class FakeClient:
    def __init__(self, script: Any) -> None:
        self.script = script
        self.sessions: list[FakeSession] = []

    async def create_session(self, **kwargs: Any) -> FakeSession:
        session = FakeSession(kwargs, self.script)
        self.sessions.append(session)
        return session


class FakeRuntime:
    state_dir = "/nonexistent-state"

    def __init__(self, client: FakeClient) -> None:
        self.client = client
        self.timeouts: list[float] = []

    def run(self, work: Any, timeout: float) -> Any:
        self.timeouts.append(timeout)
        return asyncio.run(work(self.client))


def _engine(
    script: Any,
    *,
    request_timeout_seconds: float = 30.0,
    deadline_seconds: float = 900.0,
) -> tuple[CopilotEngine, FakeClient]:
    client = FakeClient(script)
    return (
        CopilotEngine(
            FakeRuntime(client),  # type: ignore[arg-type]
            "gpt-5",
            request_timeout_seconds,
            deadline_seconds,
        ),
        client,
    )


def _spec(
    role: Role | None, events: list[str], max_iterations: int = 25
) -> AgentSpec:
    return AgentSpec(
        name="builder",
        system_prompt="You are the builder.",
        tools=tools_for(role) if role else [],
        max_iterations=max_iterations,
        audit=lambda event, _fields: events.append(event),
    )


def test_copilot_paused_test_aborts_session_and_refuses_queued_write(
    tmp_path: Path, tool_config_for
) -> None:
    started = threading.Event()
    release = threading.Event()
    config = tool_config_for(tmp_path, writable=("main.py",))

    def pause(_files):
        started.set()
        assert release.wait(5)
        raise BuilderTestPaused("test mutation")

    config["configurable"][RUN_TESTS_KEY] = pause

    async def script(session: FakeSession, _turn: int) -> Any:
        test = asyncio.create_task(session.call("run_tests"))
        assert await asyncio.to_thread(started.wait, 5)
        write = asyncio.create_task(
            session.call(
                "write_whole_file", filepath="main.py", content="x = 1"
            )
        )
        release.set()
        await asyncio.gather(test, write)
        await asyncio.Future()  # the SDK would otherwise wait for another turn

    engine, client = _engine(script, deadline_seconds=5)
    with pytest.raises(BuilderTestPaused, match="test mutation"):
        engine.run(_spec(Role.BUILDER, []), "implement", config)
    assert client.sessions[0].aborted
    assert not (tmp_path / "main.py").exists()


def test_copilot_engine_runs_tools_and_structured_output(
    tmp_path: Path, tool_config_for
) -> None:
    (tmp_path / "main.py").write_text("x = 1\n")
    events: list[str] = []
    outcome: dict[str, Any] = {}

    async def script(session: FakeSession, turn: int) -> Any:
        outcome["read"] = await session.call("read_file", filepath="main.py")
        session.emit("done", tool_requests=[])
        return _reply('{"summary": "ok"}')

    engine, client = _engine(script)
    run = engine.run(
        _spec(Role.BUILDER, events),
        "do the work",
        tool_config_for(tmp_path, writable=()),
        AgentReport,
    )

    assert run.output == AgentReport(summary="ok")
    assert outcome["read"].result_type == "success"
    assert "x = 1" in outcome["read"].text_result_for_llm
    kinds = [type(m) for m in run.messages]
    assert kinds == [HumanMessage, AIMessage, ToolMessage, AIMessage]
    tool_message = run.messages[2]
    assert isinstance(tool_message, ToolMessage)
    assert RECEIPT_KEY in tool_message.additional_kwargs
    assert run.messages[1].tool_calls[0]["name"] == "read_file"  # type: ignore[union-attr]
    assert events == [
        "agent_start",
        "tool_start",
        "tool_call",
        "llm_turn",
        "structured_output",
        "agent_end",
    ]

    session = client.sessions[0]
    options = session.kwargs
    assert options["model"] == "gpt-5"
    assert options["system_message"] == {
        "mode": "replace",
        "content": "You are the builder.",
    }
    assert options["infinite_sessions"] == {"enabled": False}
    names = {t.name for t in tools_for(Role.BUILDER)}
    assert set(options["available_tools"]) == names
    assert all(t.skip_permission for t in options["tools"])
    assert session.prompts == ["do the work"]
    assert session.schemas == [strict_schema(AgentReport)]


def test_copilot_tools_keep_faberflow_write_policy(
    tmp_path: Path, tool_config_for
) -> None:
    (tmp_path / "tests").mkdir()
    outcome: dict[str, Any] = {}

    async def script(session: FakeSession, turn: int) -> Any:
        outcome["denied"] = await session.call(
            "write_whole_file", filepath="src/evil.py", content="x = 1\n"
        )
        outcome["allowed"] = await session.call(
            "write_whole_file", filepath="tests/test_a.py", content="x = 1\n"
        )
        return _reply('{"summary": "s"}')

    engine, _ = _engine(script)
    run = engine.run(
        _spec(Role.BUILDER, []),
        "go",
        tool_config_for(tmp_path, writable=("tests/test_a.py",)),
        AgentReport,
    )

    assert outcome["denied"].result_type == "failure"
    assert not (tmp_path / "src" / "evil.py").exists()
    assert outcome["allowed"].result_type == "success"
    assert (tmp_path / "tests" / "test_a.py").is_file()
    assert len(run.tool_errors) == 1 and "may not modify" in run.tool_errors[0]


def test_copilot_tool_call_limit_and_closed_run(
    tmp_path: Path, tool_config_for
) -> None:
    (tmp_path / "main.py").write_text("x = 1\n")
    outcome: list[Any] = []

    async def script(session: FakeSession, turn: int) -> Any:
        for _ in range(3):
            outcome.append(await session.call("read_file", filepath="main.py"))
        return _reply('{"summary": "s"}')

    engine, client = _engine(script)
    run = engine.run(
        _spec(Role.ARCHITECT, [], max_iterations=2),
        "go",
        tool_config_for(tmp_path),
        AgentReport,
    )
    assert run.outcome is RunOutcome.EXHAUSTED
    assert [r.result_type for r in outcome] == [
        "success",
        "success",
        "failure",
    ]
    assert "limit" in outcome[2].text_result_for_llm

    # A call arriving after the run ended must not reach the worktree.
    late = asyncio.run(client.sessions[0].call("read_file", filepath="main.py"))
    assert late.result_type == "failure"
    assert "ended" in late.text_result_for_llm


def test_copilot_structured_output_retries_once(
    tmp_path: Path, tool_config_for
) -> None:
    answers = iter(["not json", '{"summary": "fixed"}'])

    async def script(session: FakeSession, turn: int) -> Any:
        return _reply(next(answers))

    engine, client = _engine(script)
    run = engine.run(
        _spec(None, []), "go", tool_config_for(tmp_path), AgentReport
    )
    assert run.output == AgentReport(summary="fixed")
    assert "was rejected" in client.sessions[0].prompts[1]
    assert client.sessions[0].schemas == [strict_schema(AgentReport)] * 2


def test_copilot_structured_output_failure_raises(
    tmp_path: Path, tool_config_for
) -> None:
    async def script(session: FakeSession, turn: int) -> Any:
        return _reply('{"files_touched": []}')

    engine, client = _engine(script)
    with pytest.raises(StructuredOutputError, match="AgentReport"):
        engine.run(
            _spec(None, []), "go", tool_config_for(tmp_path), AgentReport
        )
    assert len(client.sessions[0].prompts) == 2


def test_copilot_without_schema_returns_text_only(
    tmp_path: Path, tool_config_for
) -> None:
    async def script(session: FakeSession, turn: int) -> Any:
        return _reply("plain answer")

    engine, _ = _engine(script)
    run = engine.run(_spec(None, []), "go", tool_config_for(tmp_path))
    assert run.output is None
    assert run.messages[-1].content == "plain answer"
    assert run.outcome is RunOutcome.COMPLETED
    assert run.summary == "plain answer"


def test_copilot_engine_enforces_call_deadline(
    tmp_path: Path, tool_config_for
) -> None:
    async def never_returns(_session: FakeSession, _turn: int) -> Any:
        await asyncio.Event().wait()

    client = FakeClient(never_returns)
    runtime = FakeRuntime(client)
    deadline_seconds = 0.01
    engine = CopilotEngine(  # type: ignore[arg-type]
        runtime, "gpt-5", 30.0, deadline_seconds
    )

    with pytest.raises(LLMDeadlineError, match=r"0\.01s deadline"):
        engine.run(_spec(None, []), "go", tool_config_for(tmp_path))

    assert client.sessions[0].timeouts == [deadline_seconds]
    assert runtime.timeouts == [2 * deadline_seconds + 60]


def _nodes(node: Any) -> list[dict]:
    """Every schema node (field names are not nodes)."""
    found: list[dict] = []
    if isinstance(node, dict):
        found.append(node)
        for sub in node.get("properties", {}).values():
            found += _nodes(sub)
        for sub in node.get("$defs", {}).values():
            found += _nodes(sub)
        found += _nodes(node.get("items"))
        for key in ("anyOf", "oneOf", "allOf"):
            for sub in node.get(key, []):
                found += _nodes(sub)
    return found


def test_strict_schema_is_closed_and_all_required() -> None:
    schema = strict_schema(ArchitecturePlan)
    nodes = _nodes(schema)
    objects = [n for n in nodes if "properties" in n]
    assert len(objects) >= 3  # plan, contract, task
    for obj in objects:
        assert obj["additionalProperties"] is False
        assert obj["required"] == list(obj["properties"])
    # Defaulted fields become required; keywords strict mode rejects are gone.
    task = schema["$defs"]["TechnicalTask"]
    assert "signatures" in task["required"]
    assert "title" in task["properties"]  # a field, not the annotation
    rejected = {"default", "minItems", "pattern", "title"}
    assert not any(rejected & node.keys() for node in nodes)


def test_copilot_provider_lifecycle(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "ghp-test")
    config = LLMConfig.model_validate(
        {
            "default": {"provider": "copilot", "model": "gpt-5"},
            "call_deadline_seconds": 45,
        }
    )
    with EngineRegistry(config) as registry:
        registry.preflight()
        first = registry.for_agent(AgentName.BUILDER)
        assert registry.for_agent(AgentName.TASK_REVIEW) is first
        assert isinstance(first, CopilotEngine)
        assert first.deadline_seconds == 45


def test_copilot_engine_captures_assistant_usage_events(
    tmp_path: Path, tool_config_for
) -> None:
    recorded: list[tuple[str, dict[str, Any]]] = []

    async def script(session: FakeSession, _turn: int) -> Any:
        session.emit_usage(
            input_tokens=1200,
            output_tokens=150,
            cache_read_tokens=800,
            cost=0.33,
            nano_aiu=42.0,
        )
        session.emit("done", tool_requests=[])
        # Second usage without a trailing AssistantMessageData is flushed on ask()
        session.emit_usage(
            input_tokens=300,
            output_tokens=50,
            cache_read_tokens=100,
            cost=1.0,
        )
        return _reply('{"summary": "ok"}')

    spec = AgentSpec(
        name="builder",
        system_prompt="sys",
        tools=[],
        max_iterations=5,
        audit=lambda ev, fields: recorded.append((ev, fields)),
    )
    engine, _ = _engine(script)
    run = engine.run(spec, "go", tool_config_for(tmp_path), AgentReport)

    assert run.usage.calls == 2
    assert run.usage.input_tokens == 1500
    assert run.usage.output_tokens == 200
    assert run.usage.cached_tokens == 900
    assert run.usage.premium_requests == pytest.approx(1.33)
    assert (
        run.usage.format_compact()
        == "1.33 prem req · 1.5k in (900 cached) / 200 out"
    )
    (turn_event,) = [f for e, f in recorded if e == "llm_turn"]
    assert turn_event["usage"]["premium_requests"] == 0.33
    assert turn_event["usage"]["total_nano_aiu"] == 42.0
    (flushed,) = [f for e, f in recorded if e == "llm_usage"]
    assert flushed["usage"]["premium_requests"] == 1.0
    (end_event,) = [f for e, f in recorded if e == "agent_end"]
    assert end_event["usage"] == run.usage


def test_copilot_engine_enforces_investigation_limit_and_defect_stop(
    tmp_path: Path, tool_config_for
) -> None:
    (tmp_path / "main.py").write_text("x = 1\n")
    outcomes: list[Any] = []

    async def script(session: FakeSession, _turn: int) -> Any:
        for _ in range(3):
            outcomes.append(await session.call("read_file", filepath="main.py"))
        return _reply("")

    budget = ExecutionBudget.for_coding(
        max_iterations=10,
        max_tool_calls=10,
        max_investigation_calls=2,
        investigation_warn_at=1,
    )
    spec = AgentSpec(
        name="builder",
        system_prompt="sys",
        tools=tools_for(Role.BUILDER),
        max_iterations=10,
        budget=budget,
    )
    engine, _ = _engine(script)
    run = engine.run(spec, "go", tool_config_for(tmp_path))

    assert run.outcome is RunOutcome.EXHAUSTED
    assert run.stop_cause is AgentStopCause.INVESTIGATION_LIMIT
    assert "1/2 investigative calls" in outcomes[0].text_result_for_llm
    assert outcomes[2].result_type == "failure"
    assert "investigation limit reached" in outcomes[2].text_result_for_llm

    # Reaching the investigation cap still allows a mutating tool call to
    # complete the task and reset the streak.
    write_outcomes: list[Any] = []

    async def write_script(session: FakeSession, _turn: int) -> Any:
        write_outcomes.append(
            await session.call("read_file", filepath="missing.py")
        )
        write_outcomes.append(
            await session.call("read_file", filepath="main.py")
        )
        write_outcomes.append(
            await session.call("inspect_ast_exports", filepath="main.py")
        )
        write_outcomes.append(
            await session.call(
                "write_whole_file", filepath="main.py", content="x = 2\n"
            )
        )
        return _reply("updated")

    engine3, _ = _engine(write_script)
    run3 = engine3.run(
        spec, "go", tool_config_for(tmp_path, writable=("main.py",))
    )
    assert run3.outcome is RunOutcome.COMPLETED
    assert run3.stop_cause is AgentStopCause.COMPLETED
    assert run3.files_edited == ["main.py"]
    assert write_outcomes[0].result_type == "failure"
    assert "Investigative tools are now disabled" in (
        write_outcomes[2].text_result_for_llm
    )
    assert write_outcomes[3].result_type == "success"


def test_copilot_engine_planning_budget_warns_to_answer(
    tmp_path: Path, tool_config_for
) -> None:
    (tmp_path / "main.py").write_text("x = 1\n")
    outcomes: list[Any] = []

    async def script(session: FakeSession, _turn: int) -> Any:
        for _ in range(3):
            outcomes.append(await session.call("read_file", filepath="main.py"))
        return _reply("")

    spec = AgentSpec(
        name="software_architect",
        system_prompt="sys",
        tools=tools_for(Role.ARCHITECT),
        max_iterations=1,
        budget=ExecutionBudget.for_planning(
            max_iterations=1,
            max_investigation_calls=2,
            investigation_warn_at=1,
            max_active_seconds=None,
        ),
    )
    engine, _ = _engine(script)
    run = engine.run(spec, "go", tool_config_for(tmp_path))

    assert run.stop_cause is AgentStopCause.INVESTIGATION_LIMIT
    assert run.execution.reread_calls == 1
    assert "planning investigation limit" in run.summary
    assert "Return the complete plan now" in outcomes[0].text_result_for_llm
    for outcome in outcomes:
        assert "content-changing edit" not in outcome.text_result_for_llm
