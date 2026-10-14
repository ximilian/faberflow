"""`faberflow init`: scaffold project configuration, docs and prompts."""

from __future__ import annotations

import keyword
import re
from dataclasses import dataclass, field
from pathlib import Path
from string import Template

from faberflow.config import LanguageName, default_config, dump_config
from faberflow.paths import ProjectPaths
from faberflow.prompts import PROMPT_NAMES, packaged_template

GITIGNORE_ENTRIES = (
    ".faberflow/state.db*",
    ".faberflow/worktrees/",
    ".faberflow/logs/",
    ".faberflow/session",
)
LIBRARY_GITIGNORE_ENTRIES = (".venv/", "__pycache__/", "dist/", "*.egg-info/")


class ScaffoldError(ValueError):
    pass


@dataclass
class ScaffoldReport:
    created: list[Path] = field(default_factory=list)
    skipped: list[Path] = field(default_factory=list)


@dataclass(frozen=True)
class LibraryNames:
    dist_name: str
    module_name: str


def library_names(project_name: str) -> LibraryNames:
    """Derive the PyPI distribution and import names from a project name."""
    dist = re.sub(r"[^a-z0-9]+", "-", project_name.lower()).strip("-")
    module = dist.replace("-", "_")
    if not module.isidentifier() or keyword.iskeyword(module):
        raise ScaffoldError(
            f"cannot derive a Python package name from {project_name!r}; "
            "pass --name with letters, digits and hyphens, starting with a "
            "letter"
        )
    return LibraryNames(dist, module)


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
    root: Path,
    report: ScaffoldReport,
    entries: tuple[str, ...] = GITIGNORE_ENTRIES,
    header: str = "# Faberflow runtime state (sandbox-local)",
) -> None:
    path = root / ".gitignore"
    existing = (
        path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    )
    missing = [entry for entry in entries if entry not in existing]
    if not missing:
        return
    block = ["", header, *missing] if existing else [header, *missing]
    path.write_text("\n".join([*existing, *block]) + "\n", encoding="utf-8")
    if path not in report.created:
        report.created.append(path)


def scaffold_library(
    paths: ProjectPaths, names: LibraryNames, report: ScaffoldReport
) -> None:
    """Write a src-layout uv library next to the Faberflow files."""
    values = {
        "dist_name": names.dist_name,
        "module_name": names.module_name,
    }

    def render(template: str) -> str:
        return Template(packaged_template(f"library/{template}")).substitute(
            values
        )

    package = paths.root / "src" / names.module_name
    _write(
        paths.root / "pyproject.toml",
        render("pyproject.toml.tmpl"),
        False,
        report,
    )
    _write(package / "__init__.py", render("__init__.py.tmpl"), False, report)
    _write(package / "py.typed", "", False, report)
    _write(
        paths.root / "tests" / "test_package.py",
        render("test_package.py.tmpl"),
        False,
        report,
    )
    _ensure_gitignore(
        paths.root,
        report,
        LIBRARY_GITIGNORE_ENTRIES,
        "# Python build and environment artifacts",
    )


def scaffold(
    paths: ProjectPaths,
    language: LanguageName,
    *,
    project_name: str | None = None,
    force: bool = False,
    library: bool = False,
) -> ScaffoldReport:
    report = ScaffoldReport()
    name = project_name or paths.root.name
    # Validate before writing anything so a bad name leaves no partial scaffold.
    names: LibraryNames | None = None
    if library and language == "python":
        pyproject = paths.root / "pyproject.toml"
        if pyproject.exists():
            report.skipped.append(pyproject)
        else:
            names = library_names(name)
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
    _ensure_gitignore(paths.root, report)
    if names is not None:
        scaffold_library(paths, names, report)
    return report
