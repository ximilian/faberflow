"""State-blob bloat mitigation: tool-output receipts and message windowing."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.graph.message import add_messages

RECEIPT_KEY = "faberflow_receipt"
DEFAULT_MESSAGE_WINDOW = 12


def _first_line(text: str, limit: int = 160) -> str:
    line = text.strip().splitlines()[0] if text.strip() else ""
    return line if len(line) <= limit else line[: limit - 3] + "..."


def make_receipt(
    tool_name: str,
    args: Mapping[str, Any],
    output: str,
    *,
    is_error: bool = False,
) -> str:
    if is_error:
        return f"[Tool Output: {tool_name} failed: {_first_line(output)}]"
    filepath = args.get("filepath", "")
    if tool_name == "read_file":
        lines = len(output.splitlines())
        return (
            f"[Tool Output: read_file successfully read {filepath} "
            f"({lines} lines)]"
        )
    if tool_name == "search_codebase":
        matches = sum(
            1
            for line in output.splitlines()
            if line and not line.startswith("[")
        )
        query = args.get("query", "")
        return (
            f"[Tool Output: search_codebase for {query!r} "
            f"returned {matches} matches]"
        )
    if tool_name == "inspect_ast_exports":
        lines = len(output.splitlines())
        return (
            f"[Tool Output: inspect_ast_exports listed exports of {filepath} "
            f"({lines} lines)]"
        )
    return f"[Tool Output: {tool_name}: {_first_line(output)}]"


def _last_tool_turn_start(messages: Sequence[AnyMessage]) -> int:
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if isinstance(message, AIMessage) and message.tool_calls:
            return index
    return len(messages)


def sanitize_tool_history(messages: Sequence[AnyMessage]) -> list[AnyMessage]:
    """Replace heavy tool payloads with receipts in all but the current turn."""
    current_turn = _last_tool_turn_start(messages)
    result: list[AnyMessage] = []
    for index, message in enumerate(messages):
        if isinstance(message, ToolMessage) and index < current_turn:
            receipt = message.additional_kwargs.get(RECEIPT_KEY)
            if receipt and message.content != receipt:
                message = message.model_copy(update={"content": receipt})
        result.append(message)
    return result


def window_messages(
    messages: Sequence[AnyMessage], window: int = DEFAULT_MESSAGE_WINDOW
) -> list[AnyMessage]:
    """Keep system prompts, the initial task and the latest `window` messages.

    The window start is moved backwards so ToolMessages are never orphaned from
    the AIMessage that issued their tool calls (providers reject such
    histories).
    """
    if len(messages) <= window:
        return list(messages)
    pinned: list[int] = [
        i for i, m in enumerate(messages) if isinstance(m, SystemMessage)
    ]
    first_human = next(
        (i for i, m in enumerate(messages) if isinstance(m, HumanMessage)), None
    )
    if first_human is not None:
        pinned.append(first_human)
    start = max(len(messages) - window, 0)
    while start > 0 and isinstance(messages[start], ToolMessage):
        start -= 1
    keep = sorted(set(pinned) | set(range(start, len(messages))))
    return [messages[i] for i in keep]


def compact_messages(
    left: Sequence[AnyMessage] | None,
    right: Sequence[AnyMessage] | AnyMessage | None,
) -> list[AnyMessage]:
    """LangGraph reducer: append, sanitize old tool output, window history."""
    merged = add_messages(list(left or []), right if right is not None else [])
    return window_messages(
        sanitize_tool_history(merged), DEFAULT_MESSAGE_WINDOW
    )
