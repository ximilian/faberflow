"""Agent context: tool-output receipts, a file working set and a token budget.

Each turn the model sees its task, one up-to-date copy of every file it read
or edited (the working set) and as much recent history as fits the budget.
Older tool payloads are replaced by short receipts.
"""

from __future__ import annotations

import posixpath
from collections import OrderedDict
from collections.abc import Collection, Mapping, Sequence
from typing import Any

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    ToolMessage,
)

from faberflow.traceback_filter import CHARS_PER_TOKEN

RECEIPT_KEY = "faberflow_receipt"
DEFAULT_HISTORY_TOKENS = 24_000
DEFAULT_WORKING_SET_TOKENS = 16_000
# Tools whose output is a file's content (read) or changes it (edit).
FILE_TOOLS = frozenset(
    {
        "read_file",
        "replace_ast_node",
        "insert_ast_node",
        "upsert_module_statement",
        "add_import",
        "write_whole_file",
        "amend_test",
    }
)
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


def normalize_path(path: str) -> str:
    return posixpath.normpath(path.replace("\\", "/")).removeprefix("./")


def file_tool_path(name: str, args: Any) -> str | None:
    """The file a file tool read or edited, if any."""
    path = args.get("filepath") if isinstance(args, Mapping) else None
    if name in FILE_TOOLS and isinstance(path, str) and path:
        return normalize_path(path)
    return None


class WorkingSet:
    """Latest content of each file the agent read or edited, LRU-bounded.

    Models given only receipts of earlier reads re-read the same files until
    they ran out of tool calls; one current copy per file replaces that.
    """

    def __init__(self, budget_tokens: int) -> None:
        self.budget_chars = budget_tokens * CHARS_PER_TOKEN
        self._files: OrderedDict[str, str] = OrderedDict()
        # Insertion-ordered set: dict keys keep oldest eviction first.
        self._evicted: dict[str, None] = {}

    def put(self, path: str, content: str) -> None:
        self._files.pop(path, None)
        self._evicted.pop(path, None)
        self._files[path] = content
        while (
            len(self._files) > 1
            and sum(map(len, self._files.values())) > self.budget_chars
        ):
            oldest, _ = self._files.popitem(last=False)
            self._evicted[oldest] = None

    def drop(self, path: str) -> None:
        self._files.pop(path, None)
        self._evicted.pop(path, None)

    def paths(self) -> frozenset[str]:
        return frozenset(self._files)

    def evicted(self) -> tuple[str, ...]:
        """Files read earlier whose content no longer fits the view."""
        return tuple(self._evicted)

    def render(self) -> HumanMessage | None:
        if not self._files:
            return None
        parts = [
            "## Current file views",
            "The latest content of every file you read or edited in this "
            "run, refreshed after each edit. Do not read these files again.",
        ]
        for path, content in self._files.items():
            if len(content) > self.budget_chars:
                content = content[: self.budget_chars] + "\n[truncated]"
            parts.append(f"### `{path}`\n```\n{content}\n```")
        if self._evicted:
            names = ", ".join(f"`{p}`" for p in self._evicted)
            parts.append(
                "Read earlier but no longer shown (re-reading one costs a "
                f"turn; do it only if you need its exact text): {names}"
            )
        return HumanMessage("\n\n".join(parts))


def _view_receipt(name: str, path: str, output: str) -> str:
    action = "read" if name == "read_file" else _first_line(output)
    return (
        f"[Tool Output: {name}: {action}; the current content of {path} "
        "is under Current file views]"
    )


def sanitize_tool_history(
    messages: Sequence[AnyMessage],
    viewed: Collection[str] = (),
    *,
    compact_older: bool = True,
) -> list[AnyMessage]:
    """Replace tool payloads with receipts.

    Payloads of files in `viewed` become receipts in older turns (`index <
    current_turn`) because the working set already shows their content once,
    while the newest turn keeps its tool payloads expanded so the model sees
    the direct result of the tool call it just made. When `compact_older` is
    false, other older outputs stay expanded so `window_messages` only
    compacts them when the token budget requires it.
    """
    current_turn = _last_tool_turn_start(messages)
    paths = {
        call["id"]: path
        for m in messages
        if isinstance(m, AIMessage)
        for call in m.tool_calls
        if (path := file_tool_path(call["name"], call.get("args")))
    }
    result: list[AnyMessage] = []
    for index, message in enumerate(messages):
        if isinstance(message, ToolMessage):
            receipt = message.additional_kwargs.get(RECEIPT_KEY)
            path = paths.get(message.tool_call_id)
            # Already-compact outputs (e.g. duplicate-call notices) stay as is.
            if index >= current_turn:
                receipt = None
            elif (
                path is not None
                and path in viewed
                and message.status != "error"
                and message.content != receipt
            ):
                receipt = _view_receipt(
                    message.name or "", path, str(message.content)
                )
            elif not compact_older:
                receipt = None
            if receipt and message.content != receipt:
                message = message.model_copy(update={"content": receipt})
        result.append(message)
    return result


def _chars(message: AnyMessage) -> int:
    size = len(str(message.content))
    if isinstance(message, AIMessage):
        size += sum(
            len(c.get("name", ""))
            + len(c.get("id") or "")
            + len(str(c.get("args", "")))
            for c in message.tool_calls
        )
    elif isinstance(message, ToolMessage):
        size += len(message.name or "") + len(message.tool_call_id)
    return size


def _to_receipt(message: AnyMessage) -> AnyMessage:
    if not isinstance(message, ToolMessage):
        return message
    receipt = message.additional_kwargs.get(RECEIPT_KEY)
    if receipt and message.content != receipt:
        return message.model_copy(update={"content": receipt})
    return message


def window_messages(
    head: Sequence[AnyMessage],
    history: Sequence[AnyMessage],
    budget_tokens: int,
) -> list[AnyMessage]:
    """`head` always, then the newest `history` that fits the token budget.

    Older tool payloads are collapsed to receipts only when needed to fit the
    budget. The newest turn is always kept whole, and older turns that only
    partially fit are dropped so ToolMessages are never orphaned from the
    AIMessage that issued their calls (providers reject such histories).
    """
    budget = budget_tokens * CHARS_PER_TOKEN
    items = list(history)
    current_turn = _last_tool_turn_start(items)
    total = sum(map(_chars, items))
    for index in range(current_turn):
        if total <= budget:
            break
        compacted = _to_receipt(items[index])
        if compacted is not items[index]:
            total -= _chars(items[index]) - _chars(compacted)
            items[index] = compacted
    start = len(items)
    used = 0
    while start > 0:
        size = _chars(items[start - 1])
        if used + size > budget and start < len(items):
            break
        used += size
        start -= 1
    if start > current_turn:
        start = current_turn
    while 0 < start < current_turn and isinstance(items[start], ToolMessage):
        start += 1
    return [*head, *items[start:]]
