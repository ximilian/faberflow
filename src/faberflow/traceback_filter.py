"""Language-aware traceback extraction, capped to a token budget."""

from __future__ import annotations

import math
import re
from pathlib import Path

# Deterministic, offline estimate (~4 characters per token) to avoid tokenizer downloads in the sandbox.
CHARS_PER_TOKEN = 4

_PY_KEEP = re.compile(
    r"^(?:E\s{2,}|>\s|_{3,}|={3,}|FAILED |ERROR |[\w./-]+\.py:\d+:|ImportError|ModuleNotFoundError|"
    r"SyntaxError|IndentationError|\s+File \"|\w+Error:|\w+Exception:|Traceback|.*short test summary)"
)
_PY_NOISE = re.compile(r"site-packages|dist-packages|/lib/python\d|<frozen |_pytest/|pluggy/")
_GO_KEEP = re.compile(
    r"^(?:\s*--- FAIL|FAIL\b|panic:|# |\s*[\w./-]+_test\.go:\d+|\s*[\w./-]+\.go:\d+:\d+:|\s+Error Trace:|"
    r"\s+Error:|\s+Test:|\s+Messages:|\s+expected|\s+actual|\s+[\w./-]+\.go:\d+ \+0x|goroutine \d+ \[)"
)
_GO_NOISE = re.compile(r"/usr/local/go/|/usr/lib/go|/go/pkg/mod/|runtime/|testing/testing\.go")


def estimate_tokens(text: str) -> int:
    return math.ceil(len(text) / CHARS_PER_TOKEN)


def truncate_to_budget(text: str, budget_tokens: int) -> str:
    """Keep the head and tail (where summaries live) and elide the middle."""
    max_chars = budget_tokens * CHARS_PER_TOKEN
    if len(text) <= max_chars:
        return text
    marker = "\n[... output truncated by faberflow to fit the traceback budget ...]\n"
    available = max(max_chars - len(marker), 0)
    head = available * 2 // 5
    tail = available - head
    return text[:head] + marker + (text[-tail:] if tail else "")


def _relativize(text: str, worktree: Path | None) -> str:
    if worktree is None:
        return text
    prefix = str(worktree.resolve()).rstrip("/") + "/"
    return text.replace(prefix, "")


def _select(lines: list[str], keep: re.Pattern[str], noise: re.Pattern[str]) -> list[str]:
    selected: list[str] = []
    skip_continuation = False
    for line in lines:
        if noise.search(line):
            skip_continuation = True
            continue
        if keep.match(line):
            selected.append(line.rstrip())
            skip_continuation = False
        elif (
            not skip_continuation and selected and line.startswith("    ") and selected[-1].lstrip().startswith("File ")
        ):
            selected.append(line.rstrip())
    deduped: list[str] = []
    for line in selected:
        if not deduped or deduped[-1] != line:
            deduped.append(line)
    return deduped


def filter_test_output(output: str, language: str, worktree: Path | None = None, budget_tokens: int = 1500) -> str:
    text = _relativize(output, worktree)
    lines = text.splitlines()
    if language == "python":
        selected = _select(lines, _PY_KEEP, _PY_NOISE)
    elif language == "go":
        selected = _select(lines, _GO_KEEP, _GO_NOISE)
    else:
        selected = lines
    filtered = "\n".join(selected) if selected else text.strip()
    return truncate_to_budget(filtered, budget_tokens)
