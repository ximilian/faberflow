from __future__ import annotations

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


def _tool_turn(call_id: str, content: str, receipt: str) -> list:
    return [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "read_file",
                    "args": {"filepath": "main.py"},
                    "id": call_id,
                }
            ],
        ),
        ToolMessage(
            content=content,
            tool_call_id=call_id,
            name="read_file",
            additional_kwargs={RECEIPT_KEY: receipt},
        ),
    ]


def test_receipts() -> None:
    assert (
        make_receipt("read_file", {"filepath": "main.py"}, "a\n" * 142)
        == "[Tool Output: read_file successfully read main.py (142 lines)]"
    )
    assert "returned 2 matches" in make_receipt(
        "search_codebase", {"query": "x"}, "a.py:1:x\nb.py:2:x"
    )
    assert (
        make_receipt("add_import", {}, "ERROR: boom\nmore", is_error=True)
        == "[Tool Output: add_import failed: ERROR: boom]"
    )
    assert (
        make_receipt("replace_ast_node", {}, "Replaced foo in a.py")
        == "[Tool Output: replace_ast_node: Replaced foo in a.py]"
    )


def test_sanitize_keeps_current_turn_expanded() -> None:
    heavy = "x" * 10_000
    messages = [
        SystemMessage("sys"),
        HumanMessage("task"),
        *_tool_turn("1", heavy, "[receipt 1]"),
        *_tool_turn("2", heavy, "[receipt 2]"),
    ]
    sanitized = sanitize_tool_history(messages)
    assert sanitized[3].content == "[receipt 1]"
    assert sanitized[5].content == heavy
    assert messages[3].content == heavy  # input untouched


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
    assert all(m.content.startswith("[r") for m in tool_messages[:-1])
    assert tool_messages[-1].content.startswith("payload")
    assert len(compact_history(history, [], 4)) < len(history)
