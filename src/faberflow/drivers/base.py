"""Language strategy abstraction for AST inspection and structural mutation."""

from __future__ import annotations

import shutil
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

from faberflow.drivers.test_profiles import TestProfile
from faberflow.execution import run_bounded

FORMATTER_TIMEOUT_SECONDS = 60
FORMATTER_MIN_OUTPUT = 1024 * 1024


class ASTParseError(Exception):
    def __init__(self, filepath: str, message: str) -> None:
        super().__init__(f"{filepath}: {message}")
        self.filepath = filepath
        self.message = message


class SymbolNotFoundError(LookupError):
    pass


class DuplicateSymbolError(ValueError):
    pass


class FormatterError(RuntimeError):
    pass


@dataclass(frozen=True)
class Unit:
    """A top-level structural unit used for three-way structural merges.

    `stable` is False when `key` does not identify the unit across versions
    (anonymous statements, repeated declarations).
    """

    key: str
    code: str
    stable: bool = True


@dataclass(frozen=True)
class TestUnit:
    """One test function and the planned case ids it is tagged with."""

    __test__ = False

    code: str
    case_ids: frozenset[str] = frozenset()
    # Byte offsets, excluded from equality: moving a test is not a new test.
    start: int = field(default=0, compare=False)
    end: int = field(default=0, compare=False)
    expected_literal: str = ""


def mark_repeated(units: list[Unit]) -> list[Unit]:
    """Suffix repeated keys with `#n` and mark every occurrence unstable."""
    counts: dict[str, int] = {}
    for unit in units:
        counts[unit.key] = counts.get(unit.key, 0) + 1
    seen: dict[str, int] = {}
    result: list[Unit] = []
    for unit in units:
        if counts[unit.key] == 1:
            result.append(unit)
            continue
        seen[unit.key] = seen.get(unit.key, 0) + 1
        result.append(Unit(f"{unit.key}#{seen[unit.key]}", unit.code, False))
    return result


def run_formatter(argv: list[str], source: str, cwd: Path | None) -> str:
    if shutil.which(argv[0]) is None:
        return source
    proc = run_bounded(
        argv,
        cwd,
        timeout=FORMATTER_TIMEOUT_SECONDS,
        max_output_bytes=max(FORMATTER_MIN_OUTPUT, 4 * len(source)),
        stdin=source,
    )
    if proc.timed_out or proc.output_limited:
        raise FormatterError(f"{' '.join(argv)} timed out or overflowed")
    if proc.returncode != 0:
        raise FormatterError(f"{' '.join(argv)} failed: {proc.stderr.strip()}")
    return proc.stdout


class LanguageDriver(ABC):
    name: str
    extensions: tuple[str, ...]
    default_test_target: tuple[str, ...]
    test_profile: TestProfile
    default_test_command: str
    default_sdks: tuple[str, ...]
    # Toolchain artifacts a test run creates inside every worktree.
    gitignore_entries: tuple[str, ...] = ()
    # Files `case_marker_setup` may write on the session setup branch.
    case_marker_files: tuple[str, ...] = ()
    marker_files: tuple[str, ...]
    # Sandbox packages the toolchain needs beyond the SDKs, and how long a
    # full test run may take on a fresh project.
    default_apt_packages: tuple[str, ...] = ()
    default_test_timeout: int = 600

    def __init__(self, formatter: list[str] | None = None) -> None:
        self.formatter_override = formatter

    def handles(self, filepath: str) -> bool:
        return filepath.endswith(self.extensions)

    @abstractmethod
    def is_test_file(self, filepath: str) -> bool: ...

    def package_facade(self, filepath: str) -> str | None:
        """Package directory `filepath` re-exports, if it is a facade."""
        return None

    @abstractmethod
    def check_syntax(self, source: str, filepath: str) -> None:
        """Raise ASTParseError if `source` does not parse."""

    @abstractmethod
    def inspect_exports(self, source: str, filepath: str) -> str: ...

    @abstractmethod
    def replace_node(
        self, source: str, target: str, new_code: str, parent_class: str | None
    ) -> str: ...

    @abstractmethod
    def insert_node(
        self,
        source: str,
        target_class: str | None,
        new_code: str,
        position: str,
    ) -> str: ...

    @abstractmethod
    def upsert_module_statement(
        self,
        source: str,
        statement_type: str,
        variable_name: str,
        statement_code: str,
    ) -> str: ...

    @abstractmethod
    def add_import(self, source: str, import_statement: str) -> str: ...

    @abstractmethod
    def has_symbol(self, source: str, symbol: str) -> bool:
        """`symbol` is `name` or `Parent.name` for methods."""

    @abstractmethod
    def units(self, source: str, filepath: str) -> list[Unit]: ...

    @abstractmethod
    def render_units(self, units: list[Unit]) -> str: ...

    def merge_blockers(self, source: str, filepath: str) -> list[str]:
        """Reasons `units(source)` cannot be merged without losing text."""
        return []

    @abstractmethod
    def format(
        self, source: str, filepath: str, cwd: Path | None = None
    ) -> str: ...

    @abstractmethod
    def test_targets(
        self, files: list[str], root: Path | None = None
    ) -> list[str]:
        """Runner targets for `files`; `root` is the worktree they live in."""

    # --------------------------------------------------- interface contracts

    @abstractmethod
    def new_module(self, root: Path | None, rel: str, doc: str) -> str:
        """Source of a new module at `rel` holding only its documentation."""

    @abstractmethod
    def stub_errors(self, symbol: str, code: str) -> list[str]:
        """Why `code` is not one not-implemented declaration of `symbol`."""

    @abstractmethod
    def set_exports(self, source: str, names: list[str]) -> str:
        """Expose `names` as the module's public API, in the language's way."""

    def binds(self, source: str, name: str) -> bool:
        """`name` is defined (or re-exported) at module level."""
        return self.has_symbol(source, name)

    def insert_stub(self, source: str, symbol: str, code: str) -> str:
        parent, _, _ = symbol.rpartition(".")
        return self.insert_node(source, parent or None, code, "append")

    def check_modules(
        self, root: Path | None, sources: dict[str, str]
    ) -> list[str]:
        """Problems that keep the stubbed modules from importing/compiling."""
        return []

    # ------------------------------------------------- interface preservation

    @abstractmethod
    def signatures(self, source: str) -> dict[str, str]:
        """Normalized interface of each declaration, keyed `name`/`Type.name`.

        Bodies and constant values are excluded, so implementing a stub
        keeps its signature.
        """

    @abstractmethod
    def is_public(self, key: str) -> bool:
        """Whether a `signatures` key is part of the module's public API."""

    # ------------------------------------------------- planned test cases

    def test_units(self, source: str, filepath: str) -> dict[str, TestUnit]:
        """Test functions of `source`, keyed by name, with their case tags."""
        return {}

    def test_quality_notes(self, source: str, filepath: str) -> list[str]:
        """Tests that look empty or switched off, for the reviewer to judge.

        Mechanical hints only: a helper that asserts for the test looks like
        a missing assertion, so none of these is a verdict by itself.
        """
        return []

    def test_case_ids(self, source: str, filepath: str) -> dict[str, list[str]]:
        """Planned case id -> names of the tests tagged with it."""
        cases: dict[str, list[str]] = {}
        for name, unit in self.test_units(source, filepath).items():
            for case_id in unit.case_ids:
                cases.setdefault(case_id, []).append(name)
        return cases

    @abstractmethod
    def case_control(
        self,
        filepath: str,
        name: str,
        case_id: str,
        root: Path | None = None,
    ) -> tuple[list[str], str]:
        """Runner targets and the exact failure id needed as evidence."""

    def asserts_expected(self, unit: TestUnit, expected: str) -> bool:
        """False when an assertion cannot be matched unambiguously."""
        return False

    def case_marker_setup(self, root: Path) -> dict[str, str]:
        """Files (path -> new content) that register the case tag, if any.

        Applied on the session setup branch so tests tagged with planned
        case ids also run under the project's own test command.
        """
        return {}


def parse_position(position: str) -> tuple[str, str | None]:
    if position in ("append", "prepend"):
        return position, None
    kind, sep, anchor = position.partition(":")
    if sep and kind in ("before", "after") and anchor:
        return kind, anchor
    raise ValueError(
        "position must be 'append', 'prepend', "
        "'before:<name>' or 'after:<name>'"
    )
