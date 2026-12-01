"""Filesystem layout of a Faberflow project and identifier validation."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

FABERFLOW_DIRNAME = ".faberflow"
INTEGRATION_WORKTREE = "_integration"
SETUP_WORKTREE = "_setup"
REPAIR_WORKTREE_PREFIX = "_repair_"

_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
# Runtime state and local secrets are never exposed to agents or stubs.
_RESTRICTED_DIRS = frozenset({".git", FABERFLOW_DIRNAME})


class InvalidIdentifierError(ValueError):
    pass


class PathSecurityError(PermissionError):
    pass


def is_restricted(rel: str) -> bool:
    parts = PurePosixPath(rel).parts
    return bool(set(parts) & _RESTRICTED_DIRS) or any(
        p == ".env" or p.startswith(".env.") for p in parts
    )


def resolve_in_root(root: Path, filepath: str, *, write: bool = False) -> Path:
    """Resolve `filepath` inside `root`, rejecting escapes and restricted paths.

    With `write`, also reject symlink aliases, non-regular files and hard links.
    """
    if not filepath or "\x00" in filepath:
        raise PathSecurityError("empty or invalid path")
    root = root.resolve()
    candidate = (root / filepath).resolve()
    if candidate != root and not candidate.is_relative_to(root):
        raise PathSecurityError(
            f"path {filepath!r} escapes the active worktree boundary"
        )
    rel = candidate.relative_to(root).as_posix()
    if ".git" in PurePosixPath(rel).parts:
        raise PathSecurityError("access to git metadata is not permitted")
    if is_restricted(rel):
        raise PathSecurityError(f"{rel} is not accessible to agents")
    if not write:
        return candidate
    lexical = PurePosixPath(os.path.normpath(filepath)).as_posix()
    if lexical != rel:
        raise PathSecurityError(
            f"{filepath!r} reaches {rel!r} through a symlink"
        )
    if candidate.is_symlink() or (
        candidate.exists() and not candidate.is_file()
    ):
        raise PathSecurityError(f"{rel} is not a regular file")
    if candidate.exists() and candidate.stat().st_nlink > 1:
        raise PathSecurityError(f"{rel} is hard-linked elsewhere")
    return candidate


def validate_identifier(value: str, kind: str = "identifier") -> str:
    """Session/task ids end up in paths, branch names and SQL LIKE patterns."""
    if not _SAFE_ID.fullmatch(value):
        raise InvalidIdentifierError(
            f"Invalid {kind} {value!r}: use 1-64 chars of [A-Za-z0-9_-], "
            "starting alphanumeric."
        )
    return value


def task_thread_id(session_id: str, task_id: str) -> str:
    return f"{session_id}:task:{task_id}"


def parse_task_thread_id(thread_id: str) -> tuple[str, str] | None:
    session_id, sep, task_id = thread_id.partition(":task:")
    if not sep or not session_id or not task_id:
        return None
    return session_id, task_id


@dataclass(frozen=True)
class ProjectPaths:
    root: Path

    @classmethod
    def discover(cls, start: Path | None = None) -> ProjectPaths:
        """Walk upwards to the nearest dir with `.faberflow/` or a git repo."""
        start = (start or Path.cwd()).resolve()
        for candidate in (start, *start.parents):
            if (candidate / FABERFLOW_DIRNAME).is_dir():
                return cls(candidate)
        for candidate in (start, *start.parents):
            if (candidate / ".git").exists():
                return cls(candidate)
        return cls(start)

    @property
    def dir(self) -> Path:
        return self.root / FABERFLOW_DIRNAME

    @property
    def config_file(self) -> Path:
        return self.dir / "config.yaml"

    @property
    def style_file(self) -> Path:
        return self.dir / "project_style.md"

    @property
    def prompts_dir(self) -> Path:
        return self.dir / "prompts"

    @property
    def worktrees_dir(self) -> Path:
        return self.dir / "worktrees"

    @property
    def logs_dir(self) -> Path:
        return self.dir / "logs"

    @property
    def state_db(self) -> Path:
        return self.dir / "state.db"

    @property
    def cost_ledger(self) -> Path:
        """Per-call spend, kept outside `logs/` so `reset` does not erase it."""
        return self.dir / "cost" / "ledger.jsonl"

    @property
    def vendor_dir(self) -> Path:
        return self.dir / "vendor"

    @property
    def roadmap_file(self) -> Path:
        return self.dir / "roadmap.yaml"

    @property
    def roadmap_files(self) -> list[Path]:
        """Every milestone roadmap in the project, ordered by file name.

        `roadmap.yaml` is the default; further milestones are additional
        `roadmap*.yaml` files (e.g. `roadmap-billing.yaml`). Ordering by file
        name is what `roadmap run` would use for each milestone independently,
        so the aggregate status view is deterministic.
        """
        return sorted(self.dir.glob("roadmap*.yaml"))

    @property
    def session_file(self) -> Path:
        return self.dir / "session"

    @property
    def architecture_doc(self) -> Path:
        return self.root / "docs" / "architecture.md"

    @property
    def readme(self) -> Path:
        return self.root / "README.md"

    def session_logs(self, session_id: str) -> Path:
        return self.logs_dir / validate_identifier(session_id, "session id")

    def session_worktrees(self, session_id: str) -> Path:
        return self.worktrees_dir / validate_identifier(
            session_id, "session id"
        )

    def task_worktree(self, session_id: str, task_id: str) -> Path:
        return self.session_worktrees(session_id) / validate_identifier(
            task_id, "task id"
        )

    def task_scratchpad(self, session_id: str, task_id: str) -> Path:
        """The builder's persistent notes; kept out of the task worktree."""
        return self.session_logs(session_id) / (
            f"{validate_identifier(task_id, 'task id')}.scratchpad.md"
        )

    def repair_worktree(self, session_id: str, task_id: str) -> Path:
        valid_task = validate_identifier(task_id, "task id")
        return (
            self.session_worktrees(session_id)
            / f"{REPAIR_WORKTREE_PREFIX}{valid_task}"
        )

    def integration_worktree(self, session_id: str) -> Path:
        return self.session_worktrees(session_id) / INTEGRATION_WORKTREE

    def setup_worktree(self, session_id: str) -> Path:
        return self.session_worktrees(session_id) / SETUP_WORKTREE

    def read_current_session(self) -> str | None:
        if not self.session_file.is_file():
            return None
        value = self.session_file.read_text(encoding="utf-8").strip()
        return value or None

    def write_current_session(self, session_id: str) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        self.session_file.write_text(
            validate_identifier(session_id, "session id") + "\n",
            encoding="utf-8",
        )


def task_branch(
    session_id: str, task_id: str, prefix: str = "faberflow"
) -> str:
    return f"{prefix}/{session_id}/tasks/{task_id}"


def repair_branch(
    session_id: str, task_id: str, prefix: str = "faberflow"
) -> str:
    return f"{prefix}/{session_id}/repair/{task_id}"


def integration_branch(session_id: str, prefix: str = "faberflow") -> str:
    return f"{prefix}/{session_id}/integration"


def setup_branch(session_id: str, prefix: str = "faberflow") -> str:
    return f"{prefix}/{session_id}/setup"
