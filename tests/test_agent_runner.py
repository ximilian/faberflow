from __future__ import annotations

import socket
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import httpx
import pytest
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel, Field

from faberflow.agents import (
    DEADLINE_NOTE,
    INVESTIGATION_NOTE,
    OUTPUT_TRUNCATED_NOTE,
    ExecutionBudget,
    StructuredOutputError,
    ToolCallingAgent,
)
from faberflow.agents.budget import BudgetTracker
from faberflow.agents.runner import (
    DEGENERATE_TOOL_CALLS_PER_TURN,
    MAX_STALLED_TURNS,
    MAX_TOOL_CALLS_PER_TURN,
    OVERFLOW_NOTE,
    STALLED_NOTE,
    LLMDeadlineError,
    _drop_dangling_tool_calls,
    abort_model_http,
    invoke_with_deadline,
)
from faberflow.agents.suite import task_brief
from faberflow.harness import BuilderTestPaused
from faberflow.paths import ProjectPaths
from faberflow.prompts import PROMPT_NAMES, PromptLibrary
from faberflow.sanitize import RECEIPT_KEY
from faberflow.scratchpad import Scratchpad
from faberflow.state import AgentStopCause, RunOutcome
from faberflow.tools import RUN_TESTS_KEY, SCRATCHPAD_KEY, Role, tools_for
from tests.conftest import AgentReport, add_task, contract, plan_for


class ScriptedChatModel(BaseChatModel):
    responses: list[AIMessage]
    structured: Any = None
    seen: list[list[BaseMessage]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: Any = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.seen.append(list(messages))
        return ChatResult(
            generations=[ChatGeneration(message=self.responses.pop(0))]
        )

    def bind_tools(self, tools: Any, **kwargs: Any) -> ScriptedChatModel:
        return self

    def with_structured_output(
        self, schema: Any, **kwargs: Any
    ) -> RunnableLambda:  # type: ignore[override]
        def produce(messages: Any) -> Any:
            self.seen.append(list(messages))
            item = (
                self.structured.pop(0)
                if isinstance(self.structured, list)
                else self.structured
            )
            if isinstance(item, BaseException):
                raise item
            if isinstance(item, dict) and schema in item:
                return item[schema]
            return item

        return RunnableLambda(produce)


class _Engines:
    """EngineSource stub: a default engine plus per-agent engines."""

    def __init__(self, default: Any, by_agent: dict | None = None) -> None:
        self.default = default
        self.by_agent = by_agent or {}
        self.asked: list[Any] = []

    def for_agent(self, agent: Any) -> Any:
        self.asked.append(agent)
        return self.by_agent.get(agent, self.default)


def _call(name: str, call_id: str, **args: Any) -> AIMessage:
    return AIMessage(
        content="", tool_calls=[{"name": name, "args": args, "id": call_id}]
    )


def test_guarded_test_stops_remaining_calls_in_the_model_turn(
    tmp_path: Path, tool_config_for
) -> None:
    model = ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "run_tests", "args": {}, "id": "test"},
                    {
                        "name": "write_whole_file",
                        "args": {"filepath": "main.py", "content": "x = 1"},
                        "id": "write",
                    },
                ],
            )
        ]
    )
    config = tool_config_for(tmp_path, writable=("main.py",))

    def pause(_files):
        raise BuilderTestPaused("test mutation")

    config["configurable"][RUN_TESTS_KEY] = pause
    agent = ToolCallingAgent(
        model,
        name="builder",
        system_prompt="sys",
        tools=tools_for(Role.BUILDER),
        max_iterations=3,
    )
    with pytest.raises(BuilderTestPaused, match="test mutation"):
        agent.run("implement", config)
    assert len(model.seen) == 1
    assert not (tmp_path / "main.py").exists()


def test_cache_control_marks_the_system_and_task_messages_only(
    tmp_path: Path, tool_config_for
) -> None:
    marker = {"type": "ephemeral"}
    model = ScriptedChatModel(responses=[AIMessage(content="done")])
    run = ToolCallingAgent(
        model,
        name="builder",
        system_prompt="sys",
        tools=tools_for(Role.BUILDER),
        max_iterations=2,
        cache_control=marker,
    ).run("implement", tool_config_for(tmp_path))
    system, task = model.seen[0][:2]
    assert system.content == [
        {"type": "text", "text": "sys", "cache_control": marker}
    ]
    assert task.content[-1]["cache_control"] == marker
    assert run.messages[0].content == "sys"


def test_no_cache_control_leaves_messages_plain(
    tmp_path: Path, tool_config_for
) -> None:
    model = ScriptedChatModel(responses=[AIMessage(content="done")])
    ToolCallingAgent(
        model,
        name="builder",
        system_prompt="sys",
        tools=tools_for(Role.BUILDER),
        max_iterations=2,
    ).run("implement", tool_config_for(tmp_path))
    assert model.seen[0][0].content == "sys"


def test_agent_loop_executes_tools_with_receipts(
    tmp_path: Path, tool_config_for
) -> None:
    (tmp_path / "main.py").write_text("x = 1\n" * 142)
    model = ScriptedChatModel(
        responses=[
            _call("read_file", "c1", filepath="main.py"),
            _call("read_file", "c2", filepath="../escape.py"),
            _call("delete_everything", "c3"),
            AIMessage(content="done"),
        ],
        structured=AgentReport(summary="all good"),
    )
    events: list[tuple[str, dict]] = []
    agent = ToolCallingAgent(
        model,
        name="builder",
        system_prompt="sys",
        tools=tools_for(Role.BUILDER),
        max_iterations=10,
        audit=lambda e, f: events.append((e, f)),
    )
    run = agent.run("implement", tool_config_for(tmp_path), AgentReport)

    assert run.output == AgentReport(summary="all good")
    assert len(run.tool_errors) == 2
    assert any("escapes the active worktree" in e for e in run.tool_errors)
    assert any("not available" in e for e in run.tool_errors)
    tool_messages = [m for m in run.messages if isinstance(m, ToolMessage)]
    expected_receipt = (
        "[Tool Output: read_file successfully read main.py (142 lines); "
        "content omitted from older history to save context]"
    )
    assert tool_messages[0].content == expected_receipt
    assert (
        tool_messages[1].content
        == tool_messages[1].additional_kwargs[RECEIPT_KEY]
    )
    # The current turn keeps its direct tool output; later turns collapse
    # older reads to a view receipt pointing at Current file views.
    second = model.seen[1]
    assert second[2].content.startswith("## Current file views")
    assert "### `main.py`" in second[2].content and "x = 1" in second[2].content
    assert "x = 1" in second[-1].content
    third = model.seen[2]
    assert "Current file views" in third[4].content
    assert "x = 1" not in third[4].content
    assert [e for e, _ in events].count("tool_call") == 3
    start = events[0]
    assert start[0] == "agent_start"
    assert start[1]["system_prompt"] == "sys"
    assert start[1]["instruction"] == "implement"
    assert "read_file" in start[1]["tools"]
    turns = [f for e, f in events if e == "llm_turn"]
    assert turns[0]["tool_calls"][0]["args"] == {"filepath": "main.py"}
    assert turns[-1]["content"] == "done"
    calls = [f for e, f in events if e == "tool_call"]
    assert "x = 1" in calls[0]["output"]  # full output, not the receipt
    assert calls[0]["receipt"] == expected_receipt
    assert calls[1]["error"] and "escapes" in calls[1]["output"]
    (produced,) = [f for e, f in events if e == "structured_output"]
    assert produced["output"] == AgentReport(summary="all good")


def test_written_file_content_reaches_the_trail(
    tmp_path: Path, tool_config_for
) -> None:
    model = ScriptedChatModel(
        responses=[
            _call(
                "write_whole_file",
                "w1",
                filepath="new.py",
                content="VALUE = 1\n",
            ),
            AIMessage(content="done"),
        ],
        structured=AgentReport(summary="ok"),
    )
    events: list[tuple[str, dict]] = []
    ToolCallingAgent(
        model,
        name="builder",
        system_prompt="s",
        tools=tools_for(Role.BUILDER),
        max_iterations=5,
        audit=lambda e, f: events.append((e, f)),
    ).run("go", tool_config_for(tmp_path, writable=("new.py",)), AgentReport)
    (call,) = [f for e, f in events if e == "tool_call"]
    assert call["args"]["content"] == "VALUE = 1\n"


def test_duplicate_tool_calls_in_same_turn_are_deduplicated(
    tmp_path: Path, tool_config_for
) -> None:
    (tmp_path / "test_a.py").write_text("VALUE = 1\n")
    model = ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "read_file",
                        "args": {"filepath": "test_a.py"},
                        "id": "r1",
                    },
                    {
                        "name": "read_file",
                        "args": {"filepath": "test_a.py"},
                        "id": "r2",
                    },
                    {
                        "name": "write_whole_file",
                        "args": {
                            "filepath": "test_a.py",
                            "content": "VALUE = 2\n",
                        },
                        "id": "w1",
                    },
                    {
                        "name": "read_file",
                        "args": {"filepath": "test_a.py"},
                        "id": "r3",
                    },
                ],
            ),
            AIMessage(content="done"),
        ],
        structured=AgentReport(summary="ok"),
    )
    events: list[tuple[str, dict]] = []
    run = ToolCallingAgent(
        model,
        name="builder",
        system_prompt="s",
        tools=tools_for(Role.BUILDER),
        max_iterations=5,
        audit=lambda e, f: events.append((e, f)),
    ).run("go", tool_config_for(tmp_path, writable=("test_a.py",)), AgentReport)
    # Only r1, w1, and r3 (after mutation cleared the turn cache) actually ran.
    executed = [f["call_id"] for e, f in events if e == "tool_call"]
    assert executed == ["r1", "w1", "r3"]
    # The second LLM call saw all 4 tool_call_ids answered, with r2 deduplicated
    # and the views reflecting the updated file content.
    second_turn_tools = [m for m in model.seen[1] if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in second_turn_tools] == [
        "r1",
        "r2",
        "w1",
        "r3",
    ]
    assert (
        "Duplicate tool call in the same turn" in second_turn_tools[1].content
    )
    views = model.seen[1][2].content
    assert "VALUE = 2" in views and "VALUE = 1" not in views
    assert not run.tool_errors


def test_cross_turn_duplicate_read_file_is_deduplicated_until_edit(
    tmp_path: Path, tool_config_for
) -> None:
    (tmp_path / "test_a.py").write_text("VALUE = 1\n")
    model = ScriptedChatModel(
        responses=[
            _call("read_file", "r1", filepath="test_a.py"),
            _call("read_file", "r2", filepath="test_a.py"),
            _call(
                "write_whole_file",
                "w1",
                filepath="test_a.py",
                content="VALUE = 2\n",
            ),
            _call("read_file", "r3", filepath="test_a.py"),
            AIMessage(content="done"),
        ],
        structured=AgentReport(summary="ok"),
    )
    events: list[tuple[str, dict]] = []
    run = ToolCallingAgent(
        model,
        name="builder",
        system_prompt="s",
        tools=tools_for(Role.BUILDER),
        max_iterations=6,
        audit=lambda e, f: events.append((e, f)),
    ).run("go", tool_config_for(tmp_path, writable=("test_a.py",)), AgentReport)
    # r2 in turn 2 is short-circuited; r3 after w1 runs again.
    executed = [f["call_id"] for e, f in events if e == "tool_call"]
    assert executed == ["r1", "w1", "r3"]
    third_turn_tools = [m for m in model.seen[2] if isinstance(m, ToolMessage)]
    assert "Already read test_a.py in an earlier turn" in (
        third_turn_tools[-1].content
    )
    assert not run.tool_errors


def test_repeated_duplicate_reads_end_the_run_with_a_stall_diagnosis(
    tmp_path: Path, tool_config_for
) -> None:
    """A model looping on files it already has must not burn the whole budget.

    Every suppressed duplicate still costs an iteration, so without this guard
    the run ends at `max_iterations` with a generic message and no hint that
    the model never tried to edit anything.
    """
    (tmp_path / "test_a.py").write_text("VALUE = 1\n")
    model = ScriptedChatModel(
        responses=[
            _call("read_file", "r0", filepath="test_a.py"),
            *(
                _call("read_file", f"r{i}", filepath="test_a.py")
                for i in range(1, MAX_STALLED_TURNS + 1)
            ),
        ],
        structured=AgentReport(summary="ok"),
    )
    events: list[tuple[str, dict]] = []
    run = ToolCallingAgent(
        model,
        name="builder",
        system_prompt="s",
        tools=tools_for(Role.BUILDER),
        max_iterations=20,
        audit=lambda e, f: events.append((e, f)),
    ).run("go", tool_config_for(tmp_path), AgentReport)

    assert run.outcome is RunOutcome.EXHAUSTED
    assert run.summary == f"No files edited. {STALLED_NOTE}"
    # Stopped early: the remaining iterations were never spent.
    turns = [f for e, f in events if e == "llm_turn"]
    assert len(turns) == MAX_STALLED_TURNS + 1
    assert [e for e, _ in events if e == "stalled_turns"] == ["stalled_turns"]
    assert [e for e, _ in events if e == "max_iterations"] == []


def test_a_turn_that_edits_resets_the_stall_counter(
    tmp_path: Path, tool_config_for
) -> None:
    """Progress between duplicate reads is not a stall."""
    (tmp_path / "test_a.py").write_text("VALUE = 1\n")
    model = ScriptedChatModel(
        responses=[
            _call("read_file", "r0", filepath="test_a.py"),
            _call("read_file", "r1", filepath="test_a.py"),
            _call(
                "write_whole_file",
                "w1",
                filepath="test_a.py",
                content="VALUE = 2\n",
            ),
            _call("read_file", "r2", filepath="test_a.py"),
            _call("read_file", "r3", filepath="test_a.py"),
            AIMessage(content="done"),
        ],
        structured=AgentReport(summary="ok"),
    )
    run = ToolCallingAgent(
        model,
        name="builder",
        system_prompt="s",
        tools=tools_for(Role.BUILDER),
        max_iterations=10,
    ).run("go", tool_config_for(tmp_path, writable=("test_a.py",)), AgentReport)

    assert run.outcome is RunOutcome.COMPLETED
    assert run.files_edited == ["test_a.py"]


def test_a_degenerate_turn_ends_the_run_without_executing_it(
    tmp_path: Path, tool_config_for
) -> None:
    """Thousands of calls in one response is a loop, not an over-batched turn."""
    total = DEGENERATE_TOOL_CALLS_PER_TURN + 1
    for i in range(total):
        (tmp_path / f"f{i}.py").write_text(f"X = {i}\n")
    model = ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "read_file",
                        "args": {"filepath": f"f{i}.py"},
                        "id": f"c{i}",
                    }
                    for i in range(total)
                ],
            ),
            AIMessage(content="done"),
        ],
        structured=AgentReport(summary="ok"),
    )
    events: list[tuple[str, dict]] = []
    run = ToolCallingAgent(
        model,
        name="builder",
        system_prompt="s",
        tools=tools_for(Role.BUILDER),
        max_iterations=5,
        audit=lambda e, f: events.append((e, f)),
    ).run("go", tool_config_for(tmp_path), AgentReport)

    assert run.outcome is RunOutcome.EXHAUSTED
    assert run.summary == f"No files edited. {OVERFLOW_NOTE}"
    # The pathological turn is abandoned, not truncated and continued.
    assert [e for e, _ in events if e == "tool_call"] == []
    assert len([e for e, _ in events if e == "llm_turn"]) == 1
    (degenerate,) = [f for e, f in events if e == "degenerate_turn"]
    assert degenerate["tool_calls"] == total
    # The audit record stays small even though the turn was huge.
    (turn,) = [f for e, f in events if e == "llm_turn"]
    assert len(turn["tool_calls"]) == 32
    assert turn["tool_call_count"] == total


def test_agent_nudges_once_on_length_truncation_then_exhausts(
    tmp_path: Path, tool_config_for
) -> None:
    truncated = AIMessage(
        content="", response_metadata={"finish_reason": "length"}
    )
    # First length truncation nudges the model; it recovers on the next turn.
    model = ScriptedChatModel(
        responses=[
            truncated,
            _call(
                "write_whole_file",
                "w1",
                filepath="new.py",
                content="A = 1\n",
            ),
            AIMessage(content="Implemented A."),
        ],
        structured=RuntimeError("no structured call expected"),
    )
    run = ToolCallingAgent(
        model,
        name="builder",
        system_prompt="s",
        tools=tools_for(Role.BUILDER),
        max_iterations=5,
    ).run("go", tool_config_for(tmp_path, writable=("new.py",)))
    assert run.outcome is RunOutcome.COMPLETED
    assert run.files_edited == ["new.py"]
    assert "output token limit" in model.seen[1][-1].content

    # Repeated length truncation marks the run EXHAUSTED instead of COMPLETED,
    # with an explicit output-truncation stop cause rather than a generic
    # tool-call limit label.
    model2 = ScriptedChatModel(
        responses=[truncated, truncated],
        structured=RuntimeError("no structured call expected"),
    )
    run2 = ToolCallingAgent(
        model2,
        name="builder",
        system_prompt="s",
        tools=tools_for(Role.BUILDER),
        max_iterations=5,
    ).run("go", tool_config_for(tmp_path, writable=("new.py",)))
    assert run2.outcome is RunOutcome.EXHAUSTED
    assert run2.stop_cause is AgentStopCause.OUTPUT_TRUNCATED
    assert OUTPUT_TRUNCATED_NOTE in run2.summary
    assert "tool-call limit" not in run2.summary


def test_investigation_limit_warns_then_stops_and_noop_write_does_not_reset(
    tmp_path: Path, tool_config_for
) -> None:
    (tmp_path / "owned.py").write_text("import os\n\nX = 1\n")
    budget = ExecutionBudget.for_coding(
        max_iterations=10,
        max_tool_calls=20,
        max_investigation_calls=3,
        investigation_warn_at=2,
        max_active_seconds=300.0,
    )
    model = ScriptedChatModel(
        responses=[
            _call(
                "read_file", "r1", filepath="owned.py", start_line=1, end_line=1
            ),
            # No-op write: `import os` is already present, so content does not
            # change and must not reset the investigation streak.
            _call(
                "add_import",
                "w_noop",
                filepath="owned.py",
                import_statement="import os",
            ),
            _call(
                "read_file", "r2", filepath="owned.py", start_line=2, end_line=3
            ),
            AIMessage(content="should not be reached"),
        ],
        structured=RuntimeError("no structured call expected"),
    )
    events: list[tuple[str, dict]] = []
    run = ToolCallingAgent(
        model,
        name="builder",
        system_prompt="s",
        tools=tools_for(Role.BUILDER),
        max_iterations=10,
        budget=budget,
        audit=lambda e, f: events.append((e, f)),
    ).run("go", tool_config_for(tmp_path, writable=("owned.py",)))

    assert run.outcome is RunOutcome.EXHAUSTED
    assert run.stop_cause is AgentStopCause.INVESTIGATION_LIMIT
    assert INVESTIGATION_NOTE in run.summary
    assert run.files_edited == []
    assert run.execution.effective_writes == 0
    assert run.execution.read_calls == 2
    assert "2/3 investigative tool calls" in model.seen[2][-1].content
    assert [e for e, _ in events if e == "investigation_limit"] == [
        "investigation_limit"
    ]


def test_investigation_limit_ignores_failed_reads_and_grants_write_only_turn(
    tmp_path: Path, tool_config_for
) -> None:
    """Failed investigative calls do not count, and hitting the cap still
    allows one write-only turn to call `write_whole_file`.
    """
    (tmp_path / "owned.py").write_text("X = 1\n")
    budget = ExecutionBudget.for_coding(
        max_iterations=10,
        max_tool_calls=20,
        max_investigation_calls=2,
        investigation_warn_at=1,
        max_active_seconds=300.0,
    )
    model = ScriptedChatModel(
        responses=[
            # Failed search on a missing `.venv` path does not advance streak.
            _call(
                "search_codebase",
                "s_missing",
                query="notify",
                path=".venv/lib/python3.14/site-packages/textual/app.py",
            ),
            _call(
                "read_file", "r1", filepath="owned.py", start_line=1, end_line=1
            ),
            # Second successful read reaches 2/2; excess read in the same turn
            # is skipped without aborting before the write-only turn.
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "inspect_ast_exports",
                        "args": {"filepath": "owned.py"},
                        "id": "r2",
                    },
                    {
                        "name": "search_codebase",
                        "args": {"query": "X"},
                        "id": "s_excess",
                    },
                ],
            ),
            # Write-only turn: mutating tool succeeds and resets the streak.
            _call(
                "write_whole_file",
                "w1",
                filepath="tests/test_owned.py",
                content="def test_x() -> None:\n    assert False\n",
            ),
            AIMessage(content="wrote tests"),
        ],
        structured=RuntimeError("no structured call expected"),
    )
    events: list[tuple[str, dict]] = []
    run = ToolCallingAgent(
        model,
        name="builder",
        system_prompt="s",
        tools=tools_for(Role.BUILDER),
        max_iterations=10,
        budget=budget,
        audit=lambda e, f: events.append((e, f)),
    ).run("go", tool_config_for(tmp_path, writable=("tests/test_owned.py",)))

    assert run.outcome is RunOutcome.COMPLETED
    assert run.stop_cause is AgentStopCause.COMPLETED
    assert run.files_edited == ["tests/test_owned.py"]
    assert run.execution.effective_writes == 1
    assert "Investigative tools" in model.seen[3][-1].content
    assert not [e for e, _ in events if e == "investigation_limit"]

    # Calling another investigative tool on the write-only turn terminates
    # immediately with AgentStopCause.INVESTIGATION_LIMIT.
    model_refused = ScriptedChatModel(
        responses=[
            _call(
                "read_file", "r1", filepath="owned.py", start_line=1, end_line=1
            ),
            _call("inspect_ast_exports", "r2", filepath="owned.py"),
            _call("search_codebase", "s_blocked", query="X"),
            AIMessage(content="should not be reached"),
        ],
        structured=RuntimeError("no structured call expected"),
    )
    refused_events: list[tuple[str, dict]] = []
    refused = ToolCallingAgent(
        model_refused,
        name="builder",
        system_prompt="s",
        tools=tools_for(Role.BUILDER),
        max_iterations=10,
        budget=budget,
        audit=lambda e, f: refused_events.append((e, f)),
    ).run("go", tool_config_for(tmp_path, writable=("tests/test_owned.py",)))

    assert refused.outcome is RunOutcome.EXHAUSTED
    assert refused.stop_cause is AgentStopCause.INVESTIGATION_LIMIT
    assert any(
        "investigative tools are disabled" in e for e in refused.tool_errors
    )
    assert [e for e, _ in refused_events if e == "investigation_limit"] == [
        "investigation_limit"
    ]


def _scratchpad_messages(seen: list[BaseMessage]) -> list[str]:
    return [
        str(m.content)
        for m in seen
        if str(m.content).startswith("# Scratchpad")
    ]


def test_the_scratchpad_is_shown_fresh_on_every_turn(
    tmp_path: Path, tool_config_for
) -> None:
    notes = Scratchpad(tmp_path / "logs" / "t.scratchpad.md")
    model = ScriptedChatModel(
        responses=[
            _call(
                "update_scratchpad",
                "u1",
                section="progress",
                content="batch 1: green",
            ),
            _call("read_file", "r1", filepath="a.py"),
            AIMessage(content="done"),
        ],
        structured=RuntimeError("no structured call expected"),
    )
    (tmp_path / "a.py").write_text("X = 1\n")
    config = tool_config_for(tmp_path)
    config["configurable"][SCRATCHPAD_KEY] = str(notes.path)
    run = ToolCallingAgent(
        model,
        name="builder",
        system_prompt="s",
        tools=tools_for(Role.BUILDER),
        max_iterations=6,
    ).run("go", config)

    assert run.stop_cause is AgentStopCause.COMPLETED
    shown = [_scratchpad_messages(seen) for seen in model.seen]
    assert all(len(turn) == 1 for turn in shown)
    assert "(empty)" in shown[0][0] and "batch 1" not in shown[0][0]
    # Every later turn carries the update, whatever the history budget drops.
    assert all("batch 1: green" in turn[0] for turn in shown[1:])


def test_an_agent_without_a_scratchpad_sees_none(
    tmp_path: Path, tool_config_for
) -> None:
    model = ScriptedChatModel(responses=[AIMessage(content="done")])
    ToolCallingAgent(
        model,
        name="builder",
        system_prompt="s",
        tools=tools_for(Role.BUILDER),
        max_iterations=2,
    ).run("go", tool_config_for(tmp_path))
    assert _scratchpad_messages(model.seen[0]) == []


def test_bookkeeping_tools_do_not_count_as_investigation(
    tmp_path: Path, tool_config_for
) -> None:
    """A red-green loop of test runs and notes must not look like stalling."""
    notes = Scratchpad(tmp_path / "t.scratchpad.md")
    budget = ExecutionBudget.for_coding(
        max_iterations=12,
        max_tool_calls=30,
        max_investigation_calls=2,
        investigation_warn_at=1,
        max_active_seconds=None,
    )
    calls: list[list[str] | None] = []
    responses = [
        _call("run_tests", f"t{n}")
        if n % 2
        else _call(
            "update_scratchpad",
            f"u{n}",
            section="progress",
            content=f"step {n}",
        )
        for n in range(6)
    ]
    model = ScriptedChatModel(responses=[*responses, AIMessage(content="ok")])
    config = tool_config_for(tmp_path)
    config["configurable"][SCRATCHPAD_KEY] = str(notes.path)
    config["configurable"]["run_tests"] = lambda files: (
        calls.append(files) or "Outcome: passed"
    )
    run = ToolCallingAgent(
        model,
        name="builder",
        system_prompt="s",
        tools=tools_for(Role.BUILDER),
        max_iterations=12,
        budget=budget,
    ).run("go", config)

    assert run.stop_cause is AgentStopCause.COMPLETED
    assert run.outcome is RunOutcome.COMPLETED
    assert len(calls) == 3
    assert run.files_edited == []


def test_run_deadline_stops_loop_cleanly(
    tmp_path: Path, tool_config_for
) -> None:
    (tmp_path / "a.py").write_text("X = 1\n")
    ticks = iter([0.0, 1.0, 5.0, 6.0, 7.0])
    budget = ExecutionBudget.for_coding(
        max_iterations=10,
        max_tool_calls=20,
        max_investigation_calls=10,
        investigation_warn_at=8,
        max_active_seconds=4.0,
    )
    model = ScriptedChatModel(
        responses=[
            _call("read_file", "r1", filepath="a.py"),
            AIMessage(content="never reached"),
        ],
        structured=RuntimeError("no structured call expected"),
    )
    run = ToolCallingAgent(
        model,
        name="builder",
        system_prompt="s",
        tools=tools_for(Role.BUILDER),
        max_iterations=10,
        budget=budget,
        clock=lambda: next(ticks, 10.0),
    ).run("go", tool_config_for(tmp_path))

    assert run.outcome is RunOutcome.EXHAUSTED
    assert run.stop_cause is AgentStopCause.RUN_DEADLINE
    assert DEADLINE_NOTE in run.summary


def test_tool_calls_exceeding_per_turn_cap_are_rejected(
    tmp_path: Path, tool_config_for
) -> None:
    total = MAX_TOOL_CALLS_PER_TURN + 3
    for i in range(total):
        (tmp_path / f"f{i}.py").write_text(f"X = {i}\n")
    model = ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "read_file",
                        "args": {"filepath": f"f{i}.py"},
                        "id": f"c{i}",
                    }
                    for i in range(total)
                ],
                additional_kwargs={"tool_calls": ["raw"]},
            ),
            AIMessage(content="done"),
        ],
        structured=AgentReport(summary="ok"),
    )
    events: list[tuple[str, dict]] = []
    run = ToolCallingAgent(
        model,
        name="builder",
        system_prompt="s",
        tools=tools_for(Role.BUILDER),
        max_iterations=5,
        audit=lambda e, f: events.append((e, f)),
    ).run("go", tool_config_for(tmp_path), AgentReport)
    executed = [f["call_id"] for e, f in events if e == "tool_call"]
    assert len(executed) == MAX_TOOL_CALLS_PER_TURN
    assert len(run.tool_errors) == 1
    assert "3 excess tool call(s) were dropped" in run.tool_errors[0]
    ai_turns = [
        m for m in model.seen[1] if isinstance(m, AIMessage) and m.tool_calls
    ]
    assert len(ai_turns) == 1
    assert "tool_calls" not in ai_turns[0].additional_kwargs
    second_turn_tools = [m for m in model.seen[1] if isinstance(m, ToolMessage)]
    expected_ids = [f"c{i}" for i in range(MAX_TOOL_CALLS_PER_TURN + 1)]
    assert [c["id"] for c in ai_turns[0].tool_calls] == expected_ids
    assert [m.tool_call_id for m in second_turn_tools] == expected_ids
    assert second_turn_tools[-1].status == "error"
    assert "3 excess tool call(s) were dropped" in second_turn_tools[-1].content


def test_agent_stops_at_max_iterations_and_cleans_dangling_calls(
    tmp_path: Path, tool_config_for
) -> None:
    (tmp_path / "a.py").write_text("a = 1\n")
    model = ScriptedChatModel(
        responses=[
            _call("read_file", f"c{i}", filepath="a.py") for i in range(3)
        ],
        structured={"summary": "partial"},
    )
    agent = ToolCallingAgent(
        model,
        name="x",
        system_prompt="s",
        tools=tools_for(Role.BUILDER),
        max_iterations=2,
    )
    run = agent.run("go", tool_config_for(tmp_path), AgentReport)
    assert run.output == AgentReport(summary="partial")
    assert run.outcome is RunOutcome.EXHAUSTED


def test_coding_run_without_schema_never_asks_for_a_report(
    tmp_path: Path, tool_config_for
) -> None:
    model = ScriptedChatModel(
        responses=[
            _call("write_whole_file", "w1", filepath="new.py", content="A=1\n"),
            _call("write_whole_file", "w2", filepath="../x.py", content=""),
            AIMessage(content="Implemented A."),
        ],
        structured=RuntimeError("no structured call expected"),
    )
    run = ToolCallingAgent(
        model,
        name="builder",
        system_prompt="s",
        tools=tools_for(Role.BUILDER),
        max_iterations=5,
    ).run("go", tool_config_for(tmp_path, writable=("new.py",)))
    assert run.output is None
    assert run.outcome is RunOutcome.COMPLETED
    assert run.summary == "Implemented A."
    assert run.files_edited == ["new.py"]  # the rejected write is not counted
    assert len(model.seen) == 3
    assert "JSON" not in model.seen[0][1].content


def test_exhausted_coding_run_is_summarised_from_its_tool_calls(
    tmp_path: Path, tool_config_for
) -> None:
    model = ScriptedChatModel(
        responses=[
            _call("write_whole_file", "w1", filepath="new.py", content="A=1\n"),
            _call("read_file", "r1", filepath="new.py"),
        ],
        structured=RuntimeError("no structured call expected"),
    )
    events: list[tuple[str, dict]] = []
    run = ToolCallingAgent(
        model,
        name="builder",
        system_prompt="s",
        tools=tools_for(Role.BUILDER),
        max_iterations=2,
        audit=lambda e, f: events.append((e, f)),
    ).run("go", tool_config_for(tmp_path, writable=("new.py",)))
    assert run.outcome is RunOutcome.EXHAUSTED
    assert run.summary == "Edited new.py. Stopped at the tool-call limit."
    assert [e for e, _ in events if e == "structured_output"] == []


def test_drop_dangling_tool_calls() -> None:
    messages = [
        _call("read_file", "answered"),
        ToolMessage(content="ok", tool_call_id="answered"),
        _call("read_file", "dangling"),
    ]
    cleaned = _drop_dangling_tool_calls(messages)
    assert isinstance(cleaned[-1], AIMessage) and not cleaned[-1].tool_calls
    assert len(cleaned) == 3


def test_agent_without_tools_goes_straight_to_structured_output() -> None:
    class Out(BaseModel):
        value: int

    model = ScriptedChatModel(responses=[], structured=Out(value=3))
    run = ToolCallingAgent(
        model,
        name="ba",
        system_prompt="s",
        tools=[],
        max_iterations=3,
    ).run("q", {}, Out)
    assert run.output == Out(value=3)


def _structured_agent(structured: Any) -> ToolCallingAgent:
    model = ScriptedChatModel(responses=[], structured=structured)
    return ToolCallingAgent(
        model,
        name="architect",
        system_prompt="s",
        tools=[],
        max_iterations=3,
    )


@pytest.mark.parametrize(
    ("structured", "expected"),
    [
        ({"summary": 3, "extra": "x" * 5000}, "summary"),
        ({}, "summary"),
        (OutputParserException("invalid json"), "invalid json"),
    ],
    ids=["wrong-type", "missing-field", "unparseable"],
)
def test_rejected_structured_output_is_a_typed_error(
    structured: Any, expected: str
) -> None:
    with pytest.raises(StructuredOutputError) as caught:
        _structured_agent(structured).run("q", {}, AgentReport)
    error = caught.value
    assert error.schema == "AgentReport"
    assert any(expected in e for e in error.errors)
    assert "x" * 100 not in str(error)  # model input is not echoed back
    assert error.__cause__ is not None


def test_rejected_structured_output_is_traced_with_the_raw_input() -> None:
    events: list[tuple[str, dict]] = []
    agent = _structured_agent({"summary": 3, "extra": "x" * 5000})
    agent.audit = lambda e, f: events.append((e, f))
    with pytest.raises(StructuredOutputError):
        agent.run("q", {}, AgentReport)
    (rejected,) = [f for e, f in events if e == "structured_output"]
    assert rejected["schema"] == "AgentReport"
    assert any("summary" in e for e in rejected["errors"])
    assert "x" * 100 in str(rejected["detail"])  # unlike the feedback errors
    assert "output" not in rejected


def test_structured_output_retries_once_when_first_attempt_returns_none() -> (
    None
):
    model = ScriptedChatModel(
        responses=[],
        structured=[None, AgentReport(summary="recovered on retry")],
    )
    agent = ToolCallingAgent(
        model,
        name="builder",
        system_prompt="s",
        tools=[],
        max_iterations=3,
    )
    run = agent.run("q", {}, AgentReport)
    assert run.output == AgentReport(summary="recovered on retry")
    assert len(model.seen) == 2
    assert (
        "previous response could not be validated" in model.seen[1][-1].content
    )


@pytest.mark.parametrize(
    "failure", [ConnectionError("down"), TimeoutError("slow"), KeyError("x")]
)
def test_provider_and_programming_errors_are_not_schema_errors(
    failure: Exception,
) -> None:
    with pytest.raises(type(failure)):
        _structured_agent(failure).run("q", {}, AgentReport)


def test_prompt_library_injects_style_and_prefers_overrides(
    project: ProjectPaths,
) -> None:
    library = PromptLibrary(project)
    project.style_file.write_text("Use tabs never.")
    for name in PROMPT_NAMES:
        assert (
            "## Project Style Guidelines (mandatory)\n\nUse tabs never."
            in library.system_prompt(name)
        )
    (project.prompts_dir / "builder.md").write_text("CUSTOM BUILDER")
    assert library.system_prompt("builder").startswith("CUSTOM BUILDER")


def test_builder_prompt_names_every_tool_it_depends_on(
    project: ProjectPaths,
) -> None:
    """A tool is useless if the prompt never tells the agent it exists."""
    prompt = PromptLibrary(project).system_prompt("builder")
    for tool in tools_for(Role.BUILDER):
        # Reading and listing are obvious; the rest need a rule of use.
        if tool.name not in ("read_file", "inspect_ast_exports"):
            assert tool.name in prompt, tool.name
    # The two exits are stated alongside the permission to keep going.
    assert "report_roadblock" in prompt and "Do not skip, disable" in prompt


def test_the_prompts_no_longer_describe_the_red_green_split() -> None:
    assert set(PROMPT_NAMES) == {
        "business_analyst",
        "software_architect",
        "test_planner",
        "builder",
        "reconciliation",
        "technical_writer",
        "task_review",
    }


def test_planning_prompts_assign_existing_tests_a_change_invalidates(
    project: ProjectPaths,
) -> None:
    library = PromptLibrary(project)
    architect = library.system_prompt("software_architect")
    assert "existing test" in architect and "`search_codebase`" in architect
    assert "`test_files` of the task that makes the change" in architect
    planner = library.system_prompt("test_planner")
    assert "existing tests that the task's change invalidates" in planner


def test_task_brief_contains_contract_and_locks() -> None:
    brief = task_brief(
        add_task("t-add", "add"), [contract("add"), contract("mul")]
    )
    assert "calc/add.py" in brief and "tests/test_add.py" in brief
    assert "`add`" in brief and "`mul`" not in brief


def test_builder_instruction_carries_the_task_and_the_feedback(
    project: ProjectPaths, tool_config_for
) -> None:
    from faberflow.agents import LLMAgentSuite
    from faberflow.config import LimitsConfig, LLMConfig
    from faberflow.providers.langchain_engine import LangChainEngine

    task = add_task("t-add", "add")
    model = ScriptedChatModel(
        responses=[AIMessage(content="done"), AIMessage(content="done")]
    )
    suite = LLMAgentSuite(
        _Engines(LangChainEngine(model)),
        PromptLibrary(project),
        LLMConfig(),
        LimitsConfig(),
    )
    cfg = tool_config_for(project.root)
    suite.builder(task, [contract("add")], plan_for(task), "", cfg)
    first = model.seen[-1][1].content
    assert "`T1-add` (AC1, unit)" in first and "calc/add.py" in first
    assert "sent back" not in first

    suite.builder(task, [], plan_for(task), "assert 0 == 5", cfg)
    again = model.seen[-1][1].content
    assert "## Your previous build was sent back" in again
    assert "assert 0 == 5" in again


def test_the_builder_gets_its_own_larger_budget(project: ProjectPaths) -> None:
    from faberflow.agents import LLMAgentSuite
    from faberflow.config import AgentName, LimitsConfig, LLMConfig

    limits = LimitsConfig(
        max_build_iterations=77,
        max_build_tool_calls=222,
        max_build_active_seconds=999.0,
    )
    suite = LLMAgentSuite(
        _Engines(None),  # type: ignore[arg-type]
        PromptLibrary(project),
        LLMConfig(),
        limits,
    )
    builder = suite._budget_for(AgentName.BUILDER)
    assert (builder.max_iterations, builder.max_tool_calls) == (77, 222)
    assert builder.max_active_seconds == 999.0
    assert builder.require_mutation_progress
    reconcile = suite._budget_for(AgentName.RECONCILIATION)
    assert reconcile.max_tool_calls == limits.max_coding_tool_calls


def test_llm_agent_suite_roles(project: ProjectPaths, tool_config_for) -> None:
    from faberflow.agents import LLMAgentSuite
    from faberflow.config import LimitsConfig, LLMConfig
    from faberflow.providers.langchain_engine import LangChainEngine
    from faberflow.state import (
        ArchitecturePlan,
        ProjectContext,
        Requirements,
        TaskReviewVerdict,
    )

    task = add_task("t-add", "add")
    plan = ArchitecturePlan(
        overview="o", contracts=[contract("add")], tasks=[task]
    )
    requirements = Requirements(summary="s")
    approved = TaskReviewVerdict(approved=True, summary="real work")
    model = ScriptedChatModel(
        responses=[AIMessage(content="done") for _ in range(10)],
        structured={
            Requirements: requirements,
            ArchitecturePlan: plan,
            TaskReviewVerdict: approved,
        },
    )
    suite = LLMAgentSuite(
        _Engines(LangChainEngine(model)),
        PromptLibrary(project),
        LLMConfig(),
        LimitsConfig(),
    )
    cfg = tool_config_for(project.root)
    context = ProjectContext(
        language="python", readme="README", file_tree=["a.py"]
    )
    assert suite.business_analyst("obj", context) == requirements
    assert (
        suite.software_architect(
            "obj", context, requirements, "smaller", cfg
        ).output
        == plan
    )
    assert "Reviewer feedback" in model.seen[-2][1].content
    assert "# Contract rules (Python)" in model.seen[-2][1].content
    # Coding agents end with their final message: no structured call.
    built = suite.builder(
        task, [contract("add")], plan_for(task), "rejected: passes", cfg
    )
    assert built.output is None and built.summary == "done"
    assert "sent back" in model.seen[-1][1].content
    assert "`T1-add` (AC1, unit)" in model.seen[-1][1].content
    assert model.seen[-1][0].content.startswith("You are the **Builder**")
    verdict = suite.task_review(task, plan_for(task), "stub control", cfg)
    assert verdict.output == approved
    assert "stub control" in model.seen[-1][1].content
    assert model.seen[-1][0].content.startswith("You are the **Task Reviewer**")
    suite.reconciliation([task], "FAILED x", cfg)
    assert "FAILED x" in model.seen[-1][1].content
    suite.technical_writer(plan, requirements, cfg)
    assert "## Project Style Guidelines" in model.seen[-1][0].content


def test_suite_routes_each_agent_to_its_engine(
    project: ProjectPaths, tool_config_for
) -> None:
    from faberflow.agents import LLMAgentSuite
    from faberflow.config import AgentName, LimitsConfig, LLMConfig
    from faberflow.providers.langchain_engine import LangChainEngine
    from faberflow.state import ProjectContext, Requirements

    def model(summary: str) -> ScriptedChatModel:
        return ScriptedChatModel(
            responses=[], structured=Requirements(summary=summary)
        )

    default, analyst = model("default"), model("analyst")
    engines = _Engines(
        LangChainEngine(default),
        {AgentName.BUSINESS_ANALYST: LangChainEngine(analyst)},
    )
    suite = LLMAgentSuite(
        engines, PromptLibrary(project), LLMConfig(), LimitsConfig()
    )
    context = ProjectContext(language="python", readme="R", file_tree=[])
    assert suite.business_analyst("o", context).summary == "analyst"
    assert engines.asked == [AgentName.BUSINESS_ANALYST]
    assert not default.seen and analyst.seen


def test_providers_require_their_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from faberflow.config import LLMConfig
    from faberflow.providers import EngineRegistry, ProviderError

    for var in (
        "OPENAI_API_KEY",
        "OPENROUTER_API_KEY",
        "COPILOT_GITHUB_TOKEN",
        "GH_TOKEN",
        "GITHUB_TOKEN",
    ):
        monkeypatch.delenv(var, raising=False)
    config = LLMConfig.model_validate(
        {
            "default": {"provider": "openrouter", "model": "a/b"},
            "agents": {
                "technical_writer": {"provider": "copilot", "model": "m"}
            },
        }
    )
    with EngineRegistry(config) as registry:
        with pytest.raises(ProviderError, match="GITHUB_TOKEN"):
            registry.preflight()
        monkeypatch.setenv("GITHUB_TOKEN", "ghp-test")
        with pytest.raises(ProviderError, match="OPENROUTER_API_KEY"):
            registry.preflight()
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or")
        registry.preflight()


def test_openai_provider_builds_chat_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from faberflow.config import AgentName, LLMConfig
    from faberflow.providers import EngineRegistry

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    config = LLMConfig.model_validate(
        {
            "default": {"provider": "openai", "model": "m", "seed": 3},
            "options": {"openai": {"base_url": "http://localhost:9/v1"}},
        }
    )
    with EngineRegistry(config) as registry:
        engine = registry.for_agent(AgentName.BUILDER)
        assert registry.for_agent(AgentName.TASK_REVIEW) is engine
        assert engine.llm.model_name == "m"  # type: ignore[attr-defined]
        assert engine.llm.seed == 3  # type: ignore[attr-defined]
        assert engine.structured_method is None  # type: ignore[attr-defined]


class Plan(BaseModel):
    overview: str
    contracts: list[str] = []


def _agent_with_answer(
    answer: str, structured: Any = None
) -> tuple[ToolCallingAgent, ScriptedChatModel]:
    model = ScriptedChatModel(
        responses=[AIMessage(content=answer)], structured=structured
    )
    agent = ToolCallingAgent(
        model,
        name="architect",
        system_prompt="s",
        tools=tools_for(Role.BUILDER),
        max_iterations=3,
    )
    return agent, model


def test_final_json_answer_is_parsed_without_a_structured_call(
    tool_config_for, tmp_path: Path
) -> None:
    answer = 'Done.\n```json\n{"overview": "o", "contracts": ["c1", "c2"]}\n```'
    agent, model = _agent_with_answer(answer, structured=RuntimeError("no"))
    events: list[tuple[str, dict]] = []
    agent.audit = lambda e, f: events.append((e, f))

    run = agent.run("plan", tool_config_for(tmp_path), Plan)

    assert run.output == Plan(overview="o", contracts=["c1", "c2"])
    assert len(model.seen) == 1  # no second, lossy, model call
    (produced,) = [f for e, f in events if e == "structured_output"]
    assert produced["source"] == "final_message"


def test_schema_is_offered_to_a_tool_using_agent(
    tool_config_for, tmp_path: Path
) -> None:
    agent, model = _agent_with_answer('{"overview": "o"}')
    agent.run("plan", tool_config_for(tmp_path), Plan)
    first = model.seen[0][-1].content
    assert first.startswith("plan") and '"overview"' in first


def test_invalid_final_json_is_rejected_with_actionable_errors(
    tool_config_for, tmp_path: Path
) -> None:
    agent, model = _agent_with_answer(
        '{"overview": "o", "contracts": [{"module": "x"}]}',
        structured=Plan(overview="lossy"),
    )
    with pytest.raises(StructuredOutputError) as caught:
        agent.run("plan", tool_config_for(tmp_path), Plan)
    assert any("contracts" in e for e in caught.value.errors)
    assert len(model.seen) == 1


@pytest.mark.parametrize(
    "answer", ["all done", '{"unrelated": 1}', "```json\n{broken\n```"]
)
def test_answers_without_matching_json_fall_back_to_structured_call(
    answer: str, tool_config_for, tmp_path: Path
) -> None:
    agent, model = _agent_with_answer(answer, structured=Plan(overview="s"))
    run = agent.run("plan", tool_config_for(tmp_path), Plan)
    assert run.output == Plan(overview="s") and len(model.seen) == 2


def test_structured_floor_keeps_final_call_alive_after_budget_is_spent() -> (
    None
):
    now = [0.0]
    budget = ExecutionBudget.for_readonly(
        max_active_seconds=10.0, structured_min_seconds=90.0
    )
    tracker = BudgetTracker(budget, clock=lambda: now[0])
    now[0] = 100.0
    assert tracker.check_deadline()
    assert tracker.clamp_deadline(900.0) == 0.0
    assert not tracker.check_deadline(floor=90.0)
    assert tracker.clamp_deadline(900.0, floor=90.0) == 90.0


def test_hanging_model_call_hits_the_deadline() -> None:
    release = threading.Event()

    def hang(_messages: Any) -> Any:
        release.wait(5)
        return AIMessage(content="late")

    with pytest.raises(LLMDeadlineError):
        invoke_with_deadline(RunnableLambda(hang), [], {}, 0.05)
    release.set()


def test_deadline_aborts_blocked_http_call() -> None:
    listener = socket.create_server(("127.0.0.1", 0))
    accepted: list[socket.socket] = []

    def accept() -> None:
        conn, _ = listener.accept()
        accepted.append(conn)

    threading.Thread(target=accept, daemon=True).start()
    port = listener.getsockname()[1]
    http = httpx.Client(timeout=None)
    model = SimpleNamespace(root_client=SimpleNamespace(_client=http))

    def blocked(_messages: Any) -> Any:
        return http.get(f"http://127.0.0.1:{port}/")

    with pytest.raises(LLMDeadlineError):
        invoke_with_deadline(
            RunnableLambda(blocked),
            [],
            {},
            0.2,
            on_deadline=lambda: abort_model_http(model),
        )
    workers = [t for t in threading.enumerate() if t.name == "llm-call"]
    for worker in workers:
        worker.join(5)
        assert not worker.is_alive()
    for conn in accepted:
        conn.close()
    listener.close()
    http.close()


def test_engine_with_factory_gives_each_run_its_own_client() -> None:
    from faberflow.providers.langchain_engine import LangChainEngine

    clients: list[httpx.Client] = []

    def make() -> Any:
        http = httpx.Client()
        clients.append(http)
        return SimpleNamespace(root_client=SimpleNamespace(_client=http))

    engine = LangChainEngine(llm_factory=make)
    seen: list[Any] = []
    with patch.object(
        LangChainEngine, "_run", lambda self, llm, *a: seen.append(llm)
    ):
        engine.run(None, "x", {})  # type: ignore[arg-type]
        engine.run(None, "y", {})  # type: ignore[arg-type]
    assert len(clients) == 2 and seen[0] is not seen[1]
    assert all(c.is_closed for c in clients)


def test_provider_models_never_share_an_http_client() -> None:
    from faberflow.config import LLMConfig
    from faberflow.providers.langchain_engine import LangChainEngine
    from faberflow.providers.openrouter import OpenRouterProvider

    provider = OpenRouterProvider(LLMConfig())
    engine = provider.engine(provider.llm.default)
    assert isinstance(engine, LangChainEngine) and engine.llm_factory
    with patch.dict("os.environ", {"OPENROUTER_API_KEY": "k"}):
        first, second = engine.llm_factory(), engine.llm_factory()
    a, b = first.root_client._client, second.root_client._client  # type: ignore[attr-defined]
    assert a is not b
    a.close()
    assert not b.is_closed


def test_engine_keeps_a_shared_client_open_until_last_run_ends() -> None:
    from faberflow.providers.langchain_engine import LangChainEngine

    http = httpx.Client()

    def make() -> Any:
        return SimpleNamespace(root_client=SimpleNamespace(_client=http))

    engine = LangChainEngine(llm_factory=make)
    states: list[bool] = []

    def outer(self: Any, llm: Any, *a: Any) -> None:
        with patch.object(LangChainEngine, "_run", inner):
            engine.run(None, "inner", {})  # type: ignore[arg-type]

    def inner(self: Any, llm: Any, *a: Any) -> None:
        states.append(http.is_closed)

    with patch.object(LangChainEngine, "_run", outer):
        engine.run(None, "outer", {})  # type: ignore[arg-type]
    assert states == [False]
    assert http.is_closed


def test_deadline_passes_results_and_errors_through() -> None:
    ok = RunnableLambda(lambda _m: "fine")
    assert invoke_with_deadline(ok, [], {}, 5) == "fine"
    assert invoke_with_deadline(ok, [], {}, None) == "fine"

    def boom(_messages: Any) -> Any:
        raise ConnectionError("down")

    with pytest.raises(ConnectionError):
        invoke_with_deadline(RunnableLambda(boom), [], {}, 5)


def test_agent_tracks_openrouter_cost_and_structured_raw_usage(
    tmp_path: Path, tool_config_for
) -> None:
    (tmp_path / "a.py").write_text("x = 1\n")
    turn_msg = _call("read_file", "c1", filepath="a.py")
    turn_msg.usage_metadata = {
        "input_tokens": 1200,
        "output_tokens": 80,
        "total_tokens": 1280,
        "input_token_details": {"cache_read": 600},
    }
    turn_msg.response_metadata = {
        "model_name": "anthropic/claude-sonnet-4.5",
        "finish_reason": "tool_calls",
        "token_usage": {
            "prompt_tokens": 1200,
            "completion_tokens": 80,
            "total_tokens": 1280,
            "cost": 0.0042,
            "cost_details": {"upstream_inference_cost": 0.0042},
        },
    }
    final_turn = AIMessage(
        content="all done",
        usage_metadata={
            "input_tokens": 1500,
            "output_tokens": 40,
            "total_tokens": 1540,
            "input_token_details": {"cache_read": 1000},
        },
        response_metadata={
            "model_name": "anthropic/claude-sonnet-4.5",
            "finish_reason": "stop",
            "token_usage": {"cost": 0.0031},
        },
    )
    raw_struct_fail = AIMessage(
        content="",
        usage_metadata={
            "input_tokens": 500,
            "output_tokens": 20,
            "total_tokens": 520,
        },
        response_metadata={"token_usage": {"cost": 0.001}},
    )
    raw_struct_ok = AIMessage(
        content="",
        usage_metadata={
            "input_tokens": 550,
            "output_tokens": 25,
            "total_tokens": 575,
        },
        response_metadata={"token_usage": {"cost": 0.0012}},
    )
    model = ScriptedChatModel(
        responses=[turn_msg, final_turn],
        structured=[
            {
                "raw": raw_struct_fail,
                "parsed": None,
                "parsing_error": OutputParserException("bad json"),
            },
            {
                "raw": raw_struct_ok,
                "parsed": AgentReport(summary="done"),
                "parsing_error": None,
            },
        ],
    )
    events: list[tuple[str, dict[str, Any]]] = []
    agent = ToolCallingAgent(
        model,
        name="builder",
        system_prompt="s",
        tools=tools_for(Role.BUILDER),
        max_iterations=5,
        audit=lambda e, f: events.append((e, f)),
    )
    run = agent.run("go", tool_config_for(tmp_path), AgentReport)

    assert run.output == AgentReport(summary="done")
    assert run.usage.calls == 4
    assert run.usage.input_tokens == 3750
    assert run.usage.output_tokens == 165
    assert run.usage.cached_tokens == 1600
    assert run.usage.cost_usd == pytest.approx(0.0095)
    assert (
        run.usage.format_compact()
        == "$0.0095 · 3.8k in (1.6k cached) / 165 out"
    )
    turns = [f for e, f in events if e == "llm_turn"]
    assert turns[0]["usage"]["cost"] == 0.0042
    assert turns[0]["usage"]["cost_details"] == {
        "upstream_inference_cost": 0.0042
    }
    (retry_usage,) = [f for e, f in events if e == "llm_usage"]
    assert retry_usage["usage"]["cost"] == 0.001
    (produced,) = [f for e, f in events if e == "structured_output"]
    assert produced["usage"]["cost"] == 0.0012
    (ended,) = [f for e, f in events if e == "agent_end"]
    assert ended["usage"] == run.usage


def test_rereading_an_evicted_file_runs_and_is_counted(
    tmp_path: Path, tool_config_for
) -> None:
    (tmp_path / "a.py").write_text("A = 1\n" * 30)
    (tmp_path / "b.py").write_text("B = 1\n" * 30)
    model = ScriptedChatModel(
        responses=[
            _call("read_file", "r1", filepath="a.py"),
            _call("read_file", "r2", filepath="b.py"),
            _call("read_file", "r3", filepath="a.py"),
            AIMessage(content="done"),
        ],
        structured=AgentReport(summary="ok"),
    )
    events: list[tuple[str, dict]] = []
    run = ToolCallingAgent(
        model,
        name="software_architect",
        system_prompt="s",
        tools=tools_for(Role.ARCHITECT),
        max_iterations=6,
        working_set_tokens=50,  # one file fits, so a.py is evicted by b.py
        audit=lambda e, f: events.append((e, f)),
    ).run("go", tool_config_for(tmp_path), AgentReport)

    # a.py left the view, so its content was not suppressed but re-read.
    assert [f["call_id"] for e, f in events if e == "tool_call"] == [
        "r1",
        "r2",
        "r3",
    ]
    assert run.execution.reread_calls == 1
    assert run.files_read == ["a.py", "b.py"]
    assert "Read earlier but no longer shown" in model.seen[2][2].content


def test_planning_budget_warns_to_plan_then_forces_the_answer(
    tmp_path: Path, tool_config_for
) -> None:
    (tmp_path / "a.py").write_text("\n".join(f"A{i} = {i}" for i in range(9)))
    budget = ExecutionBudget.for_planning(
        max_iterations=10,
        max_investigation_calls=3,
        investigation_warn_at=2,
        max_active_seconds=None,
    )
    model = ScriptedChatModel(
        responses=[
            _call(
                "read_file", f"r{i}", filepath="a.py", start_line=i, end_line=i
            )
            for i in range(1, 4)
        ],
        structured=AgentReport(summary="plan"),
    )
    events: list[tuple[str, dict]] = []
    run = ToolCallingAgent(
        model,
        name="software_architect",
        system_prompt="s",
        tools=tools_for(Role.ARCHITECT),
        max_iterations=10,
        budget=budget,
        audit=lambda e, f: events.append((e, f)),
    ).run("go", tool_config_for(tmp_path), AgentReport)

    assert run.outcome is RunOutcome.EXHAUSTED
    assert run.stop_cause is AgentStopCause.INVESTIGATION_LIMIT
    assert run.output == AgentReport(summary="plan")
    assert "planning investigation limit" in run.summary
    assert "Return the complete plan now" in model.seen[2][-1].content
    forced = model.seen[-1][-1].content
    assert "tool budget is spent" in forced and "placeholder" in forced
    assert [e for e, _ in events if e == "investigation_limit"]


def _truncated() -> dict:
    return {
        "raw": AIMessage(
            content="", response_metadata={"finish_reason": "length"}
        ),
        "parsed": None,
        "parsing_error": None,
    }


def test_truncated_structured_answer_is_retried_briefly(
    tmp_path: Path, tool_config_for
) -> None:
    model = ScriptedChatModel(
        responses=[], structured=[_truncated(), AgentReport(summary="ok")]
    )
    events: list[tuple[str, dict]] = []
    run = ToolCallingAgent(
        model,
        name="business_analyst",
        system_prompt="s",
        tools=[],
        max_iterations=1,
        audit=lambda e, f: events.append((e, f)),
    ).run("go", tool_config_for(tmp_path), AgentReport)

    assert run.output == AgentReport(summary="ok")
    assert "output token limit" in model.seen[1][-1].content
    (cut,) = [f for e, f in events if e == "output_truncated"]
    assert cut["iteration"] == -1


def test_structured_answer_truncated_twice_is_reported_as_such(
    tmp_path: Path, tool_config_for
) -> None:
    model = ScriptedChatModel(
        responses=[], structured=[_truncated(), _truncated()]
    )
    agent = ToolCallingAgent(
        model,
        name="business_analyst",
        system_prompt="s",
        tools=[],
        max_iterations=1,
    )
    with pytest.raises(StructuredOutputError) as caught:
        agent.run("go", tool_config_for(tmp_path), AgentReport)

    assert caught.value.truncated
    assert any("token limit" in e for e in caught.value.errors)


def test_architect_gets_planning_limits_and_the_plan_to_revise(
    project: ProjectPaths,
) -> None:
    from faberflow.agents import AgentRun, LLMAgentSuite
    from faberflow.config import LimitsConfig, LLMConfig
    from faberflow.state import ArchitecturePlan, ProjectContext, Requirements

    plan = ArchitecturePlan(
        overview="o",
        contracts=[contract("add")],
        tasks=[add_task("t-add", "add")],
    )
    seen: list[tuple[Any, str]] = []

    class Spy:
        def run(self, spec, instruction, config, schema=None):
            seen.append((spec, instruction))
            return AgentRun(output=plan)

    limits = LimitsConfig()
    suite = LLMAgentSuite(
        _Engines(Spy()), PromptLibrary(project), LLMConfig(), limits
    )
    context = ProjectContext(language="python", readme="R", file_tree=["a.py"])
    requirements = Requirements(summary="s")

    suite.software_architect("obj", context, requirements, "", {})
    suite.software_architect(
        "obj", context, requirements, "fix it", {}, previous_plan=plan
    )
    suite.software_architect_offline(
        "obj", context, requirements, "", "### `a.py`\nA = 1", {}
    )

    spec, cold = seen[0]
    assert spec.tools and spec.budget.planning
    assert spec.working_set_tokens == limits.planning_working_set_tokens
    assert spec.budget.max_investigation_calls == (
        limits.max_planning_investigation_calls
    )
    assert "Previously approved plan" not in cold
    _, revise = seen[1]
    assert "Previously approved plan" in revise and "fix it" in revise
    offline_spec, offline = seen[2]
    assert not offline_spec.tools
    assert "Your tools are no longer available" in offline
    assert "A = 1" in offline
