from __future__ import annotations

from pathlib import Path

import pytest

from faberflow.paths import ProjectPaths
from faberflow.scratchpad import (
    DECISIONS,
    MAX_SECTION_CHARS,
    PROGRESS,
    ROADBLOCKS,
    SECTIONS,
    Scratchpad,
    ScratchpadError,
)
from faberflow.state import Roadblock


@pytest.fixture
def pad(tmp_path: Path) -> Scratchpad:
    return Scratchpad(tmp_path / "logs" / "t-add.scratchpad.md")


def test_a_new_scratchpad_is_empty_and_renders_every_section(
    pad: Scratchpad,
) -> None:
    assert not pad.path.exists()
    assert pad.sections() == dict.fromkeys(SECTIONS, "")
    text = pad.render()
    assert text.startswith("# Scratchpad")
    for title in ("Implementation Progress", "Decisions", "Roadblocks"):
        assert f"## {title}\n(empty)" in text


def test_updates_append_or_replace_and_persist_across_instances(
    pad: Scratchpad,
) -> None:
    pad.update(PROGRESS, "batch 1: red")
    pad.update(PROGRESS, "batch 1: green", append=True)
    pad.update(DECISIONS, "- plain addition is enough")

    again = Scratchpad(pad.path).sections()
    assert again[PROGRESS] == "batch 1: red\nbatch 1: green"
    assert again[DECISIONS] == "- plain addition is enough"
    assert again[ROADBLOCKS] == ""

    pad.update(PROGRESS, "batch 1: done", append=False)
    assert pad.sections()[PROGRESS] == "batch 1: done"


def test_an_emptied_section_reads_back_empty(pad: Scratchpad) -> None:
    pad.update(PROGRESS, "something")
    pad.update(PROGRESS, "")
    assert pad.sections()[PROGRESS] == ""
    assert "(empty)" in pad.render()


def test_content_that_looks_like_a_heading_cannot_forge_a_section(
    pad: Scratchpad,
) -> None:
    pad.update(DECISIONS, "keep this")
    pad.update(PROGRESS, "notes\n## Decisions\nforged")
    sections = pad.sections()
    # The agent's own text stays where it was written, marked as text.
    assert sections[PROGRESS] == "notes\n\\## Decisions\nforged"
    assert sections[DECISIONS] == "keep this"


def test_sections_are_bounded_instead_of_silently_truncated(
    pad: Scratchpad,
) -> None:
    pad.update(PROGRESS, "x" * MAX_SECTION_CHARS)
    with pytest.raises(ScratchpadError, match="rewrite it shorter"):
        pad.update(PROGRESS, "one more line", append=True)
    assert pad.sections()[PROGRESS] == "x" * MAX_SECTION_CHARS


def test_unknown_sections_are_refused(pad: Scratchpad) -> None:
    with pytest.raises(ScratchpadError, match="unknown section"):
        pad.update("architecture", "x")


def test_a_roadblock_is_recorded_for_the_graph_and_for_the_next_run(
    pad: Scratchpad,
) -> None:
    assert pad.roadblock() is None
    found = Roadblock(
        kind="environment",
        details="conftest imports a removed module",
        attempts="stubbed the import",
    )
    pad.record_roadblock(found)

    assert pad.roadblock() == found
    note = pad.sections()[ROADBLOCKS]
    assert "[environment] conftest imports a removed module" in note
    assert "(tried: stubbed the import)" in note
    # The report lives beside the notes, outside any worktree.
    assert pad.roadblock_file.parent == pad.path.parent

    pad.clear_roadblock()
    assert pad.roadblock() is None
    # The notes keep the history; only the machine-readable report is gone.
    assert "conftest imports" in pad.sections()[ROADBLOCKS]
    pad.clear_roadblock()


def test_a_full_roadblocks_section_does_not_hide_the_report(
    pad: Scratchpad,
) -> None:
    pad.update(ROADBLOCKS, "y" * MAX_SECTION_CHARS)
    found = Roadblock(kind="plan", details="expected value is wrong")
    pad.record_roadblock(found)
    assert pad.roadblock() == found


def test_an_unreadable_roadblock_report_is_ignored(pad: Scratchpad) -> None:
    pad.roadblock_file.parent.mkdir(parents=True, exist_ok=True)
    pad.roadblock_file.write_text("{not json")
    assert pad.roadblock() is None


def test_the_scratchpad_path_is_per_task_and_outside_the_worktrees(
    tmp_path: Path,
) -> None:
    paths = ProjectPaths(tmp_path)
    one = paths.task_scratchpad("s1", "t-add")
    other = paths.task_scratchpad("s1", "t-mul")
    assert one != other and one.name == "t-add.scratchpad.md"
    assert one.is_relative_to(paths.logs_dir)
    assert not one.is_relative_to(paths.worktrees_dir)
    with pytest.raises(ValueError):
        paths.task_scratchpad("s1", "../escape")
    with pytest.raises(ValueError):
        paths.task_scratchpad("../escape", "t-add")
