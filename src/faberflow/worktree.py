"""Git worktree lifecycle under `.faberflow/worktrees/<session>/<name>`."""

from __future__ import annotations

import shutil
import threading
from dataclasses import dataclass
from pathlib import Path

from faberflow.git import GitError, run_git
from faberflow.paths import ProjectPaths, validate_identifier

# Serialises operations that mutate the shared `.git` directory (worktree
# add/remove, branch ops).
_GIT_LOCK = threading.RLock()


class WorktreeSafetyError(RuntimeError):
    pass


@dataclass(frozen=True)
class WorktreeDir:
    session_id: str
    name: str
    path: Path

    @property
    def mtime(self) -> float:
        return self.path.stat().st_mtime


class WorktreeManager:
    def __init__(self, paths: ProjectPaths) -> None:
        self.paths = paths

    @property
    def repo(self) -> Path:
        return self.paths.root

    def _guard(self, path: Path) -> Path:
        resolved = path.resolve()
        base = self.paths.worktrees_dir.resolve()
        if resolved == base or not resolved.is_relative_to(base):
            raise WorktreeSafetyError(
                f"refusing to operate on {resolved}: outside {base}"
            )
        return resolved

    def registered(self) -> set[Path]:
        out = run_git(self.repo, "worktree", "list", "--porcelain")
        return {
            Path(line.split(" ", 1)[1]).resolve()
            for line in out.splitlines()
            if line.startswith("worktree ")
        }

    def ensure(self, path: Path, branch: str, start_point: str) -> Path:
        """Create (or reuse) a worktree at `path` on `branch`.

        A new branch starts from `start_point`. Unknown directories at
        `path` are never deleted implicitly.
        """
        path = self._guard(path)
        with _GIT_LOCK:
            if path in self.registered() and path.is_dir():
                current = run_git(
                    path, "rev-parse", "--abbrev-ref", "HEAD"
                ).strip()
                if current != branch:
                    raise WorktreeSafetyError(
                        f"worktree {path} is on {current!r}, "
                        f"expected {branch!r}"
                    )
                return path
            if path.exists() and any(path.iterdir()):
                raise WorktreeSafetyError(
                    f"{path} exists but is not a registered worktree; "
                    "inspect it, then remove it or run `faberflow gc`"
                )
            if path.exists():
                path.rmdir()
            run_git(self.repo, "worktree", "prune")
            path.parent.mkdir(parents=True, exist_ok=True)
            branch_exists = bool(
                run_git(self.repo, "branch", "--list", branch).strip()
            )
            if branch_exists:
                run_git(self.repo, "worktree", "add", "-q", str(path), branch)
            else:
                run_git(
                    self.repo,
                    "worktree",
                    "add",
                    "-q",
                    "-b",
                    branch,
                    str(path),
                    start_point,
                )
        return path

    def remove(self, path: Path, *, delete_branch: str | None = None) -> None:
        path = self._guard(path)
        with _GIT_LOCK:
            if path in self.registered():
                try:
                    run_git(
                        self.repo, "worktree", "remove", "--force", str(path)
                    )
                except GitError:
                    shutil.rmtree(path, ignore_errors=True)
            elif path.exists():
                shutil.rmtree(path)
            run_git(self.repo, "worktree", "prune")
            if (
                delete_branch
                and run_git(
                    self.repo, "branch", "--list", delete_branch
                ).strip()
            ):
                run_git(self.repo, "branch", "-D", delete_branch)

    def prune(self) -> None:
        with _GIT_LOCK:
            run_git(self.repo, "worktree", "prune")

    def is_dirty(self, path: Path) -> bool:
        """True for uncommitted changes or anything unverifiable as clean."""
        if self._guard(path) not in self.registered():
            return True
        try:
            status = run_git(
                path, "status", "--porcelain", "--untracked-files=all"
            )
        except GitError:
            return True
        return bool(status.strip())

    def list_dirs(self) -> list[WorktreeDir]:
        root = self.paths.worktrees_dir
        if not root.is_dir():
            return []
        found: list[WorktreeDir] = []
        for session_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            for wt in sorted(p for p in session_dir.iterdir() if p.is_dir()):
                found.append(WorktreeDir(session_dir.name, wt.name, wt))
        return found

    def prunable(self) -> list[str]:
        out = run_git(self.repo, "worktree", "list", "--porcelain")
        entries, current = [], ""
        for line in out.splitlines():
            if line.startswith("worktree "):
                current = line.split(" ", 1)[1]
            elif line.startswith("prunable") and current:
                entries.append(current)
        return entries

    def task_path(self, session_id: str, task_id: str) -> Path:
        return self.paths.task_worktree(
            validate_identifier(session_id), validate_identifier(task_id)
        )
