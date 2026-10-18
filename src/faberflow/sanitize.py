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

RECEIPT_KEY = "faberflow_receipt"
# Keep the full content of the 3 most recent successful `read_file` calls across
# turns. Agents commonly inspect 2-3 files across consecutive turns before
# mutating code; replacing `read_file` outputs with receipts on the very next
# turn caused models to mistake receipts for empty/broken reads and loop
# re-reading the same files until `max_tool_iterations` was exhausted.
MAX_RECENT_READ_FILES = 3
# Bare receipts made models believe the tool had returned nothing.
_OMITTED = "; content omitted from older history to save context"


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
            f"({lines} lines){_OMITTED}]"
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
            f"returned {matches} matches{_OMITTED}]"
        )
    if tool_name == "inspect_ast_exports":
        lines = len(output.splitlines())
        return (
            f"[Tool Output: inspect_ast_exports listed exports of {filepath} "
            f"({lines} lines){_OMITTED}]"
        )
    return f"[Tool Output: {tool_name}: {_first_line(output)}]"


def _last_tool_turn_start(messages: Sequence[AnyMessage]) -> int:
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if isinstance(message, AIMessage) and message.tool_calls:
            return index
    return len(messages)


def _is_retained_read(message: AnyMessage) -> bool:
    if not isinstance(message, ToolMessage):
        return False
    if message.name != "read_file" or message.status == "error":
        return False
    receipt = message.additional_kwargs.get(RECEIPT_KEY)
    return bool(receipt and message.content != receipt)


def sanitize_tool_history(messages: Sequence[AnyMessage]) -> list[AnyMessage]:
    """Replace heavy tool payloads with receipts in all but the current turn.

    The `MAX_RECENT_READ_FILES` most recent successful `read_file` outputs are
    also kept expanded across turns so the model can reference recently read
    files without re-reading them.
    """
    current_turn = _last_tool_turn_start(messages)
    recent_reads = set(
        [i for i, m in enumerate(messages) if _is_retained_read(m)][
            -MAX_RECENT_READ_FILES:
        ]
    )
    result: list[AnyMessage] = []
    for index, message in enumerate(messages):
        if (
            isinstance(message, ToolMessage)
            and index < current_turn
            and index not in recent_reads
        ):
            receipt = message.additional_kwargs.get(RECEIPT_KEY)
            if receipt and message.content != receipt:
                message = message.model_copy(update={"content": receipt})
        result.append(message)
    return result


def window_messages(
    messages: Sequence[AnyMessage], window: int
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


def compact_history(
    existing: Sequence[AnyMessage],
    new: Sequence[AnyMessage],
    window: int,
) -> list[AnyMessage]:
    """Append, sanitize old tool output and window the persisted history."""
    return window_messages(sanitize_tool_history([*existing, *new]), window)
