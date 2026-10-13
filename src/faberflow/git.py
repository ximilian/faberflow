"""Thin, shell-free wrapper around the git CLI."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

_FALLBACK_IDENTITY = {
    "GIT_AUTHOR_NAME": "Faberflow",
    "GIT_AUTHOR_EMAIL": "faberflow@localhost",
    "GIT_COMMITTER_NAME": "Faberflow",
    "GIT_COMMITTER_EMAIL": "faberflow@localhost",
}
# Repository hooks are project code; automated commits must not run them.
_NO_HOOKS = ("-c", f"core.hooksPath={os.devnull}")


class GitError(RuntimeError):
    def __init__(self, args: list[str], returncode: int, stderr: str) -> None:
        super().__init__(
            f"git {' '.join(args)} failed ({returncode}): {stderr.strip()}"
        )
        self.returncode = returncode
        self.stderr = stderr


def run_git(
    cwd: Path, *args: str, check: bool = True, env: dict[str, str] | None = None
) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        env={**os.environ, **(env or {})},
        check=False,
    )
    if check and proc.returncode != 0:
        raise GitError(list(args), proc.returncode, proc.stderr or proc.stdout)
    return proc.stdout


def _identity_env(cwd: Path) -> dict[str, str]:
    has_email = run_git(cwd, "config", "user.email", check=False).strip()
    has_name = run_git(cwd, "config", "user.name", check=False).strip()
    if has_email and has_name:
        return {}
    return {k: v for k, v in _FALLBACK_IDENTITY.items() if k not in os.environ}


def head_commit(cwd: Path) -> str:
    return run_git(cwd, "rev-parse", "HEAD").strip()


def resolve_commit(cwd: Path, ref: str) -> str:
    return run_git(cwd, "rev-parse", "--verify", f"{ref}^{{commit}}").strip()


OPERATION_TRAILER = "Faberflow-Operation"


def with_operation(message: str, operation_id: str) -> str:
    return f"{message}\n\n{OPERATION_TRAILER}: {operation_id}"


def commit_operation(cwd: Path, commit: str = "HEAD") -> str:
    """The operation id recorded in `commit`'s trailer, or ''."""
    return run_git(
        cwd,
        "log",
        "-1",
        f"--format=%(trailers:key={OPERATION_TRAILER},valueonly)",
        commit,
    ).strip()


def current_branch(cwd: Path) -> str:
    return run_git(cwd, "rev-parse", "--abbrev-ref", "HEAD").strip()


def is_clean(cwd: Path) -> bool:
    return not run_git(cwd, "status", "--porcelain").strip()


def commit_all(
    cwd: Path,
    message: str,
    *,
    allow_empty: bool = False,
    paths: list[str] | None = None,
) -> str | None:
    """Stage everything (or only `paths`) and commit.

    With `paths`, only those paths are committed even if others are staged.
    Returns the new sha, or None if nothing changed.
    """
    if paths is None:
        run_git(cwd, "add", "-A")
        pathspec: list[str] = []
    elif not paths:
        return None
    else:
        run_git(cwd, "add", "-A", "--", *paths)
        pathspec = ["--", *paths]
    staged = run_git(cwd, "diff", "--cached", "--name-only", *pathspec)
    if not allow_empty and not staged.strip():
        return None
    args = [*_NO_HOOKS, "commit", "-q", "-m", message]
    if allow_empty:
        args.append("--allow-empty")
    run_git(cwd, *args, *pathspec, env=_identity_env(cwd))
    return head_commit(cwd)


def commit_merge(cwd: Path, message: str) -> str:
    run_git(
        cwd,
        *_NO_HOOKS,
        "commit",
        "-q",
        "--no-edit",
        "-m",
        message,
        env=_identity_env(cwd),
    )
    return head_commit(cwd)


def revert(cwd: Path, commit: str) -> None:
    run_git(
        cwd,
        *_NO_HOOKS,
        "revert",
        "--no-edit",
        commit,
        env=_identity_env(cwd),
    )


def changed_paths(cwd: Path) -> list[str]:
    """Every path with staged, unstaged or untracked changes (incl. renames)."""
    out = run_git(
        cwd, "status", "--porcelain=v1", "-z", "--untracked-files=all"
    )
    paths: set[str] = set()
    entries = iter(out.split("\0"))
    for entry in entries:
        if len(entry) < 4:
            continue
        paths.add(entry[3:])
        if entry[0] in "RC":
            paths.add(next(entries, ""))
    return sorted(p for p in paths if p)


def changed_files(cwd: Path, since: str | None = None) -> list[str]:
    """Paths changed vs `since` (default: working tree vs HEAD)."""
    if since is None:
        return changed_paths(cwd)
    tracked = run_git(cwd, "diff", "-z", "--name-only", since).split("\0")
    return sorted({p for p in (*tracked, *changed_paths(cwd)) if p})


def hard_reset(cwd: Path, commit: str) -> None:
    run_git(cwd, "reset", "-q", "--hard", commit)
    run_git(cwd, "clean", "-q", "-fd")


def merge_in_progress(cwd: Path) -> bool:
    return bool(
        run_git(
            cwd, "rev-parse", "-q", "--verify", "MERGE_HEAD", check=False
        ).strip()
    )


def is_ancestor(cwd: Path, ancestor: str, descendant: str = "HEAD") -> bool:
    proc = subprocess.run(
        ["git", "merge-base", "--is-ancestor", ancestor, descendant],
        cwd=cwd,
        capture_output=True,
        check=False,
    )
    return proc.returncode == 0


def ls_files(cwd: Path, limit: int = 500) -> list[str]:
    return run_git(cwd, "ls-files").splitlines()[:limit]


def show_stage(cwd: Path, stage: int, path: str) -> str | None:
    proc = subprocess.run(
        ["git", "show", f":{stage}:{path}"],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout if proc.returncode == 0 else None


def conflicted_files(cwd: Path) -> list[str]:
    return sorted(
        set(run_git(cwd, "diff", "--name-only", "--diff-filter=U").splitlines())
    )
