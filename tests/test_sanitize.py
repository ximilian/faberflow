from __future__ import annotations

import pytest
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from faberflow.sanitize import (
    RECEIPT_KEY,
    compact_history,
    make_receipt,
    sanitize_tool_history,
    window_messages,
)


def _tool_turn(
    call_id: str,
    content: str,
    receipt: str,
    *,
    tool: str = "read_file",
    status: str = "success",
) -> list:
    return [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": tool,
                    "args": {"filepath": "main.py"},
                    "id": call_id,
                }
            ],
        ),
        ToolMessage(
            content=content,
            tool_call_id=call_id,
            name=tool,
            status=status,
            additional_kwargs={RECEIPT_KEY: receipt},
        ),
    ]


@pytest.mark.parametrize(
    ("tool", "args", "output", "is_error", "expected"),
    [
        (
            "read_file",
            {"filepath": "main.py"},
            "a\n" * 142,
            False,
            "[Tool Output: read_file successfully read main.py (142 lines); "
            "content omitted from older history to save context]",
        ),
        (
            "search_codebase",
            {"query": "x"},
            "a.py:1:x\nb.py:2:x",
            False,
            "[Tool Output: search_codebase for 'x' returned 2 matches; "
            "content omitted from older history to save context]",
        ),
        (
            "search_codebase",
            {"query": "x"},
            "[no matches]",
            False,
            "[Tool Output: search_codebase for 'x' returned 0 matches; "
            "content omitted from older history to save context]",
        ),
        (
            "inspect_ast_exports",
            {"filepath": "a.py"},
            "def f(): ...\nclass C: ...",
            False,
            "[Tool Output: inspect_ast_exports listed exports of a.py "
            "(2 lines); content omitted from older history to save context]",
        ),
        (
            "add_import",
            {},
            "ERROR: boom\nmore",
            True,
            "[Tool Output: add_import failed: ERROR: boom]",
        ),
        (
            "replace_ast_node",
            {},
            "Replaced foo in a.py",
            False,
            "[Tool Output: replace_ast_node: Replaced foo in a.py]",
        ),
    ],
    ids=["read", "search", "search-empty", "inspect", "error", "mutation"],
)
def test_receipts(
    tool: str,
    args: dict[str, str],
    output: str,
    is_error: bool,
    expected: str,
) -> None:
    assert make_receipt(tool, args, output, is_error=is_error) == expected


def test_sanitize_keeps_current_turn_expanded() -> None:
    heavy = "x" * 10_000
    messages = [
        SystemMessage("sys"),
        HumanMessage("task"),
        *_tool_turn("1", heavy, "[receipt 1]", tool="search_codebase"),
        *_tool_turn("2", heavy, "[receipt 2]", tool="search_codebase"),
    ]
    sanitized = sanitize_tool_history(messages)
    assert sanitized[3].content == "[receipt 1]"
    assert sanitized[5].content == heavy
    assert messages[3].content == heavy  # input untouched


def test_sanitize_keeps_three_most_recent_read_files_across_turns() -> None:
    messages = [
        SystemMessage("sys"),
        HumanMessage("task"),
        *_tool_turn("r1", "file-1", "[receipt r1]"),
        *_tool_turn("r2", "file-2", "[receipt r2]"),
        *_tool_turn("err", "ERROR: missing", "[receipt err]", status="error"),
        *_tool_turn("r3", "file-3", "[receipt r3]"),
        *_tool_turn("r4", "file-4", "[receipt r4]"),
        *_tool_turn("s1", "matches", "[receipt s1]", tool="search_codebase"),
    ]
    sanitized = sanitize_tool_history(messages)
    tool_contents = [
        (m.tool_call_id, m.content)
        for m in sanitized
        if isinstance(m, ToolMessage)
    ]
    assert tool_contents == [
        ("r1", "[receipt r1]"),
        ("r2", "file-2"),
        ("err", "[receipt err]"),
        ("r3", "file-3"),
        ("r4", "file-4"),
        ("s1", "matches"),
    ]


def test_window_pins_system_and_initial_task_without_orphaning_tool_messages() -> (
    None
):
    messages = [SystemMessage("sys"), HumanMessage("task")]
    for i in range(10):
        messages += _tool_turn(str(i), f"out{i}", f"[r{i}]")
    windowed = window_messages(messages, window=3)
    assert windowed[0].content == "sys"
    assert windowed[1].content == "task"
    first_after_pins = windowed[2]
    assert isinstance(first_after_pins, AIMessage)
    tool_ids = {m.tool_call_id for m in windowed if isinstance(m, ToolMessage)}
    call_ids = {
        c["id"]
        for m in windowed
        if isinstance(m, AIMessage)
        for c in m.tool_calls
    }
    assert tool_ids <= call_ids


def test_window_noop_when_short() -> None:
    messages = [SystemMessage("s"), HumanMessage("h")]
    assert window_messages(messages, 12) == messages


def test_compact_history_appends_sanitizes_and_windows() -> None:
    history = [HumanMessage("task", id="h")]
    for i in range(20):
        history = compact_history(
            history, _tool_turn(str(i), "payload" * 100, f"[r{i}]"), 12
        )
    assert history[0].content == "task"
    assert len(history) <= 13
    tool_messages = [m for m in history if isinstance(m, ToolMessage)]
    assert all(m.content.startswith("[r") for m in tool_messages[:-3])
    assert all(m.content.startswith("payload") for m in tool_messages[-3:])
    assert len(compact_history(history, [], 4)) < len(history)
