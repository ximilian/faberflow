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
    WorkingSet,
    file_tool_path,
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


def test_viewed_files_become_receipts_in_older_turns_only() -> None:
    messages = [
        *_tool_turn("r1", "file-1", "[receipt r1]"),
        *_tool_turn("err", "ERROR: missing", "[receipt err]", status="error"),
        *_tool_turn("s1", "matches", "[receipt s1]", tool="search_codebase"),
        *_tool_turn("r2", "file-2", "[receipt r2]"),
    ]
    contents = {
        m.tool_call_id: m.content
        for m in sanitize_tool_history(messages, {"main.py"})
        if isinstance(m, ToolMessage)
    }
    assert contents["r1"] == (
        "[Tool Output: read_file: read; the current content of main.py is "
        "under Current file views]"
    )
    assert contents["r2"] == "file-2"
    assert contents["err"] == "[receipt err]"
    assert contents["s1"] == "[receipt s1]"
    # Without the view, older turns use the standard receipt.
    plain = sanitize_tool_history(messages)
    assert plain[1].content == "[receipt r1]"
    assert plain[-1].content == "file-2"


@pytest.mark.parametrize(
    ("path", "expected"),
    [("./calc/../calc/a.py", "calc/a.py"), ("calc\\b.py", "calc/b.py")],
)
def test_file_tool_paths_are_normalized(path: str, expected: str) -> None:
    assert file_tool_path("read_file", {"filepath": path}) == expected
    assert file_tool_path("search_codebase", {"filepath": path}) is None


def test_working_set_keeps_the_latest_copy_and_evicts_least_recent() -> None:
    views = WorkingSet(budget_tokens=10)  # 40 characters
    views.put("a.py", "a" * 15)
    views.put("b.py", "b" * 15)
    views.put("a.py", "A" * 15)
    views.put("c.py", "c" * 15)
    assert views.paths() == {"a.py", "c.py"}
    rendered = views.render()
    assert rendered is not None
    assert "A" * 15 in rendered.content and "a" * 15 not in rendered.content
    assert rendered.content.index("a.py") < rendered.content.index("c.py")
    views.put("big.py", "x" * 100)
    assert views.paths() == {"big.py"}
    rendered = views.render()
    assert rendered is not None and "[truncated]" in rendered.content
    views.drop("big.py")
    assert views.render() is None


def test_window_keeps_head_newest_turn_and_whole_tool_turns() -> None:
    head = [SystemMessage("sys"), HumanMessage("task")]
    history: list = []
    for i in range(10):
        history += _tool_turn(str(i), "o" * 400, f"[r{i}]")
    windowed = window_messages(head, history, budget_tokens=40)
    assert windowed[:2] == head
    kept = windowed[2:]
    assert isinstance(kept[0], AIMessage)
    assert kept[-1] is history[-1]
    assert len(kept) < len(history)
    tool_ids = {m.tool_call_id for m in kept if isinstance(m, ToolMessage)}
    call_ids = {
        c["id"] for m in kept if isinstance(m, AIMessage) for c in m.tool_calls
    }
    assert tool_ids == call_ids
    # Even a tiny budget keeps the newest turn whole.
    assert window_messages(head, history, budget_tokens=1)[2:] == history[-2:]
    assert window_messages(head, history, 100_000) == [*head, *history]


def test_window_compacts_older_tool_outputs_before_dropping_turns() -> None:
    head = [SystemMessage("sys"), HumanMessage("task")]
    history = sanitize_tool_history(
        [
            *_tool_turn("1", "a" * 400, "[r1]", tool="search_codebase"),
            *_tool_turn("2", "b" * 400, "[r2]", tool="inspect_ast_exports"),
            *_tool_turn("3", "c" * 40, "[r3]", tool="search_codebase"),
        ],
        compact_older=False,
    )
    # Within budget: all three turns keep their full tool outputs.
    full = window_messages(head, history, budget_tokens=500)
    assert [m.content for m in full if isinstance(m, ToolMessage)] == [
        "a" * 400,
        "b" * 400,
        "c" * 40,
    ]
    # Tighter budget: oldest tool output becomes its receipt, turn 2 stays full,
    # and no turns are dropped yet.
    partial = window_messages(head, history, budget_tokens=160)
    assert [m.content for m in partial if isinstance(m, ToolMessage)] == [
        "[r1]",
        "b" * 400,
        "c" * 40,
    ]


def test_window_drops_older_multi_tool_turn_that_partially_fits() -> None:
    head = [SystemMessage("sys"), HumanMessage("task")]
    big_calls = [
        {"name": "read_file", "args": {"filepath": f"f{i}.py"}, "id": f"b{i}"}
        for i in range(20)
    ]
    big_turn = [
        AIMessage(content="", tool_calls=big_calls),
        *[
            ToolMessage(
                content=f"[receipt b{i}]",
                tool_call_id=f"b{i}",
                name="read_file",
                status="success",
                additional_kwargs={RECEIPT_KEY: f"[receipt b{i}]"},
            )
            for i in range(20)
        ],
    ]
    newest_turn = _tool_turn("new", "ok", "[rnew]")
    history = [*big_turn, *newest_turn]
    # Budget fits `newest_turn` plus a few trailing ToolMessages of `big_turn`,
    # but not all of `big_turn`: `big_turn` must be evicted rather than kept.
    windowed = window_messages(head, history, budget_tokens=50)
    assert windowed == [*head, *newest_turn]


def test_working_set_names_what_it_evicted() -> None:
    views = WorkingSet(budget_tokens=10)  # 40 characters
    views.put("a.py", "a" * 25)
    assert views.evicted() == ()
    views.put("b.py", "b" * 25)
    assert views.evicted() == ("a.py",)
    rendered = views.render()
    assert rendered is not None
    assert (
        "no longer shown" in rendered.content and "`a.py`" in rendered.content
    )
    # Reading it again brings it back and evicts the other.
    views.put("a.py", "a" * 25)
    assert views.evicted() == ("b.py",)
    views.drop("b.py")
    assert views.evicted() == ()
