"""`faberflow init`: scaffold project configuration, docs and prompts."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from string import Template

from faberflow.config import LanguageName, default_config, dump_config
from faberflow.drivers import driver_class
from faberflow.paths import ProjectPaths
from faberflow.prompts import PROMPT_NAMES, RETIRED_PROMPTS, packaged_template

GITIGNORE_ENTRIES = (
    ".faberflow/state.db*",
    ".faberflow/worktrees/",
    ".faberflow/logs/",
    ".faberflow/session",
    ".faberflow/vendor/",
)


@dataclass
class ScaffoldReport:
    created: list[Path] = field(default_factory=list)
    skipped: list[Path] = field(default_factory=list)


def _write(
    path: Path, content: str, force: bool, report: ScaffoldReport
) -> None:
    if path.exists() and not force:
        report.skipped.append(path)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    report.created.append(path)


def _ensure_gitignore(
    root: Path, entries: tuple[str, ...], report: ScaffoldReport
) -> None:
    path = root / ".gitignore"
    existing = (
        path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    )
    missing = [entry for entry in entries if entry not in existing]
    if not missing:
        return
    block = (
        ["", "# Faberflow runtime state (sandbox-local)", *missing]
        if existing
        else ["# Faberflow runtime state (sandbox-local)", *missing]
    )
    path.write_text("\n".join([*existing, *block]) + "\n", encoding="utf-8")
    report.created.append(path)


def scaffold(
    paths: ProjectPaths,
    language: LanguageName,
    *,
    project_name: str | None = None,
    force: bool = False,
) -> ScaffoldReport:
    report = ScaffoldReport()
    name = project_name or paths.root.name
    config = default_config(language, name)
    _write(paths.config_file, dump_config(config), force, report)
    _write(
        paths.style_file, packaged_template("project_style.md"), force, report
    )
    _write(
        paths.architecture_doc,
        packaged_template("architecture.md"),
        force,
        report,
    )
    readme = Template(packaged_template("README.md")).safe_substitute(
        project_name=name, sandbox_name=config.sandbox.name
    )
    _write(paths.readme, readme, force, report)
    for prompt in PROMPT_NAMES:
        _write(
            paths.prompts_dir / f"{prompt}.md",
            packaged_template(f"prompts/{prompt}.md"),
            force,
            report,
        )
    _ensure_gitignore(
        paths.root,
        (*GITIGNORE_ENTRIES, *driver_class(language).gitignore_entries),
        report,
    )
    return report


def refresh_prompts(paths: ProjectPaths) -> list[Path]:
    """Update `.faberflow/prompts/*.md` that differ from packaged templates."""
    if not paths.prompts_dir.is_dir():
        return []
    updated: list[Path] = []
    for prompt in PROMPT_NAMES:
        target = paths.prompts_dir / f"{prompt}.md"
        expected = packaged_template(f"prompts/{prompt}.md")
        if (
            not target.is_file()
            or target.read_text(encoding="utf-8") != expected
        ):
            target.write_text(expected, encoding="utf-8")
            updated.append(target)
    return updated


def retire_prompts(paths: ProjectPaths) -> list[Path]:
    """Delete prompt files of agents that no longer exist."""
    removed: list[Path] = []
    for prompt in RETIRED_PROMPTS:
        target = paths.prompts_dir / f"{prompt}.md"
        if target.is_file():
            target.unlink()
            removed.append(target)
    return removed
