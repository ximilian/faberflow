"""Per-task scratchpad: the builder's persistent memory.

One builder run owns a task from its first test to its last refactor, but a
run can end early (budget, crash, a failed check, a human decision) and the
next one starts with an empty conversation. The scratchpad is what carries
over: batch progress, design decisions and open blockers, in the builder's
own words. It lives next to the audit logs, never in the task worktree, so it
cannot trip the ownership checks or leak into a merge.

The read-only context (task brief, interface, test plan) is not stored here:
it is rendered from the plan on every run, so it cannot drift.
"""

from __future__ import annotations

import contextlib
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

from faberflow.state import Roadblock

PROGRESS = "progress"
DECISIONS = "decisions"
ROADBLOCKS = "roadblocks"
SECTION_TITLES: dict[str, str] = {
    PROGRESS: "Implementation Progress",
    DECISIONS: "Decisions",
    ROADBLOCKS: "Roadblocks",
}
SECTIONS = tuple(SECTION_TITLES)
# A bounded section is what makes it safe to keep the scratchpad in every
# model call. The builder is told to condense instead of silently losing text.
MAX_SECTION_CHARS = 4_000
_EMPTY = "(empty)"
_HEADING = "## "


class ScratchpadError(ValueError):
    """The requested scratchpad change is not allowed."""


def _parse(text: str) -> dict[str, str]:
    by_title = {title: key for key, title in SECTION_TITLES.items()}
    sections = dict.fromkeys(SECTIONS, "")
    current: str | None = None
    lines: list[str] = []

    def flush() -> None:
        if current is not None:
            body = "\n".join(lines).strip()
            sections[current] = "" if body == _EMPTY else body

    for line in text.splitlines():
        if line.startswith(_HEADING) and line[len(_HEADING) :] in by_title:
            flush()
            current = by_title[line[len(_HEADING) :]]
            lines = []
        elif current is not None:
            lines.append(line)
    flush()
    return sections


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _escape_headings(text: str) -> str:
    """Keep the agent's own `## ...` lines from becoming sections."""
    return "\n".join(
        f"\\{line}" if line.startswith(_HEADING) else line
        for line in text.splitlines()
    )


def _body(sections: dict[str, str]) -> str:
    return "\n\n".join(
        f"{_HEADING}{SECTION_TITLES[key]}\n{sections[key] or _EMPTY}"
        for key in SECTIONS
    )


@dataclass(frozen=True)
class Scratchpad:
    path: Path

    @property
    def roadblock_file(self) -> Path:
        stem = self.path.name.removesuffix(".scratchpad.md")
        return self.path.with_name(f"{stem}.roadblock.json")

    def sections(self) -> dict[str, str]:
        if not self.path.is_file():
            return dict.fromkeys(SECTIONS, "")
        return _parse(self.path.read_text(encoding="utf-8"))

    def render(self) -> str:
        """The scratchpad as the builder sees it."""
        return f"# Scratchpad\n\n{_body(self.sections())}"

    def update(
        self, section: str, content: str, *, append: bool = False
    ) -> str:
        if section not in SECTION_TITLES:
            raise ScratchpadError(
                f"unknown section {section!r}; use one of {', '.join(SECTIONS)}"
            )
        sections = self.sections()
        text = _escape_headings(content.strip())
        if append and sections[section]:
            text = f"{sections[section]}\n{text}".strip()
        if len(text) > MAX_SECTION_CHARS:
            raise ScratchpadError(
                f"the {section} section would be {len(text)} characters "
                f"(limit {MAX_SECTION_CHARS}); rewrite it shorter with "
                "mode='replace', keeping only what you still need"
            )
        sections[section] = text
        _atomic_write(self.path, _body(sections) + "\n")
        return f"Updated {section} ({len(text)} characters)"

    # -------------------------------------------------------- roadblocks

    def record_roadblock(self, roadblock: Roadblock) -> None:
        """Remember a blocker for the graph and for the next run."""
        _atomic_write(
            self.roadblock_file, roadblock.model_dump_json(indent=2) + "\n"
        )
        entry = f"- [{roadblock.kind}] {roadblock.details}"
        if roadblock.attempts:
            entry += f" (tried: {roadblock.attempts})"
        # The roadblock file is what the graph reads; a full section must
        # not hide the report.
        with contextlib.suppress(ScratchpadError):
            self.update(ROADBLOCKS, entry, append=True)

    def roadblock(self) -> Roadblock | None:
        if not self.roadblock_file.is_file():
            return None
        try:
            return Roadblock.model_validate_json(
                self.roadblock_file.read_text(encoding="utf-8")
            )
        except ValueError:
            return None

    def clear_roadblock(self) -> None:
        self.roadblock_file.unlink(missing_ok=True)
