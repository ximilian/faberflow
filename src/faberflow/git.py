"""Thin, shell-free wrapper around the git CLI."""

from __future__ import annotations

import hashlib
import os
import shutil
import stat
import subprocess
import tempfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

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


def describe_revision(cwd: Path) -> str:
    """Short commit hash of `cwd` (with `-dirty` if modified), or ''."""
    if not (cwd / ".git").exists():
        return ""
    try:
        return run_git(
            cwd,
            "describe",
            "--always",
            "--dirty",
            "--exclude=*",
            check=False,
        ).strip()
    except OSError:
        return ""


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


def restore_paths(cwd: Path, paths: list[str]) -> None:
    """Discard uncommitted changes to `paths`, tracked or not.

    Used to undo a candidate that must not be committed. Untracked paths are
    private to the attempt (nothing in HEAD records them), so removing them is
    the only way to return the worktree to HEAD.
    """
    if not paths:
        return
    in_head = set(
        run_git(cwd, "ls-tree", "-r", "-z", "--name-only", "HEAD").split("\0")
    )
    tracked = [rel for rel in paths if rel in in_head]
    if tracked:
        run_git(cwd, "checkout", "HEAD", "--", *tracked)
    for rel in paths:
        if rel not in in_head:
            run_git(cwd, "rm", "-q", "--cached", "--ignore-unmatch", "--", rel)
            (cwd / rel).unlink(missing_ok=True)


def is_clean(cwd: Path) -> bool:
    return not run_git(cwd, "status", "--porcelain").strip()


def candidate_tree(cwd: Path) -> str:
    """The tree a commit would contain, without staging the builder's work."""
    index = run_git(cwd, "rev-parse", "--git-path", "index").strip()
    with tempfile.TemporaryDirectory() as tmp:
        candidate = Path(tmp) / "index"
        shutil.copyfile(cwd / index, candidate)
        env = {"GIT_INDEX_FILE": str(candidate)}
        run_git(cwd, "add", "-A", env=env)
        return run_git(cwd, "write-tree", env=env).strip()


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


def start_merge(cwd: Path, branch: str) -> None:
    run_git(
        cwd,
        *_NO_HOOKS,
        "merge",
        "--no-ff",
        "--no-commit",
        branch,
        env=_identity_env(cwd),
    )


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


def changed_files(cwd: Path, before: str, after: str) -> list[str]:
    """Paths changed between Git trees, including both sides of renames."""
    paths = run_git(
        cwd, "diff", "-z", "--name-only", "--no-renames", before, after, "--"
    )
    return [p for p in paths.split("\0") if p]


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


def conflicted_paths(cwd: Path) -> set[str]:
    """Paths with unresolved merge conflicts in the working tree."""
    out = run_git(cwd, "diff", "--name-only", "--diff-filter=U")
    return {line for line in out.splitlines() if line}


def detached_merge(cwd: Path, first: str, second: str, message: str) -> str:
    """Commit merging `second` into `first` without touching any worktree.

    The identity, dates and signing are pinned, so the same inputs always
    produce the same commit: a replay after a crash finds the commit it
    already merged instead of creating a twin. Raises `GitError` on a
    conflict.
    """
    tree = run_git(
        cwd, "merge-tree", "--write-tree", "--no-messages", first, second
    ).splitlines()[0]
    date = run_git(cwd, "log", "-1", "--format=%cI", second).strip()
    env = {
        **_FALLBACK_IDENTITY,
        "GIT_AUTHOR_DATE": date,
        "GIT_COMMITTER_DATE": date,
    }
    return run_git(
        cwd,
        "-c",
        "commit.gpgSign=false",
        "commit-tree",
        tree,
        "-p",
        first,
        "-p",
        second,
        "-m",
        message,
        env=env,
    ).strip()


def merge_branch(
    cwd: Path,
    branch: str,
    message: str,
    *,
    owned_paths: Iterable[str] | None = None,
) -> bool:
    """Merge `branch` with a merge commit unless HEAD already contains it.

    When `owned_paths` is given, a conflict confined entirely to paths
    outside it is resolved by taking `branch`'s side: the merging task does
    not own those files, so its own side can only be stale or placeholder
    content (for example a pre-stub left over from an earlier, superseded
    setup commit) while `branch` is the authoritative source for them. A
    conflict that touches any `owned_paths` entry is a genuine collision and
    is left for a human: the merge is aborted before the error propagates.

    When `owned_paths` is omitted (the default), any conflict aborts the
    merge before the error propagates, as before.

    Before committing an auto-resolved conflict, every resolved path is
    verified byte-for-byte against `branch`'s own blob. This guards against
    a resolution that silently lands on the wrong side (for example `--ours`
    being applied, or an interrupted/partial `checkout --theirs`), which
    would otherwise commit `branch`'s dependency as a quiet regression back
    to stale or stubbed content instead of the dependency's real, completed
    work.
    """
    if is_ancestor(cwd, branch):
        return False
    owned = None if owned_paths is None else set(owned_paths)
    try:
        run_git(
            cwd,
            *_NO_HOOKS,
            "merge",
            "--no-ff",
            "-q",
            "-m",
            message,
            branch,
            env=_identity_env(cwd),
        )
    except GitError:
        if not merge_in_progress(cwd):
            raise
        conflicted = conflicted_paths(cwd)
        if owned is None or not conflicted or conflicted & owned:
            run_git(cwd, "merge", "--abort")
            raise
        for path in sorted(conflicted):
            run_git(cwd, "checkout", "--theirs", "--", path)
            run_git(cwd, "add", "--", path)
        mismatched = [
            path
            for path in sorted(conflicted)
            if run_git(cwd, "show", f":{path}", check=False)
            != (file_at(cwd, branch, path) or "")
        ]
        if mismatched:
            run_git(cwd, "merge", "--abort")
            raise GitError(
                ["merge", "--no-ff", branch],
                1,
                "Auto-resolution of unowned conflict(s) "
                f"{', '.join(mismatched)} did not match {branch}'s content; "
                "aborted instead of committing a silent regression.",
            ) from None
        run_git(
            cwd,
            *_NO_HOOKS,
            "commit",
            "--no-edit",
            env=_identity_env(cwd),
        )
    return True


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


def file_at(cwd: Path, commit: str, path: str) -> str | None:
    """Content of `path` at `commit`, or None if it did not exist there."""
    proc = subprocess.run(
        ["git", "show", f"{commit}:{path}"],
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


@dataclass(frozen=True)
class TreeSnapshot:
    head: str
    index: Mapping[str, str]
    files: Mapping[str, str]


@dataclass(frozen=True)
class TreeChanges:
    paths: tuple[str, ...] = ()
    head_moved: bool = False

    def __bool__(self) -> bool:
        return self.head_moved or bool(self.paths)

    def describe(self) -> str:
        return ", ".join(
            [*self.paths, *(["HEAD moved"] if self.head_moved else [])]
        )


_MISSING = "missing"


def _fingerprint(root: Path, rel: str, linked_dirs: dict[str, str]) -> str:
    parent = ""
    for part in PurePosixPath(rel).parts[:-1]:
        parent = f"{parent}/{part}" if parent else part
        if parent not in linked_dirs:
            target = root / parent
            linked_dirs[parent] = (
                os.readlink(target) if target.is_symlink() else ""
            )
        if linked_dirs[parent]:
            # Never follow a directory symlink out of the worktree.
            return f"under-link:{parent}->{linked_dirs[parent]}"
    path = root / rel
    try:
        st = path.lstat()
    except FileNotFoundError, NotADirectoryError:
        return _MISSING
    if stat.S_ISLNK(st.st_mode):
        return f"link:{os.readlink(path)}"
    if not stat.S_ISREG(st.st_mode):
        return f"other:{stat.S_IFMT(st.st_mode):o}"
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return f"file:{st.st_mode & 0o111:o}:{digest.hexdigest()}"


def snapshot_tree(cwd: Path) -> TreeSnapshot:
    """Capture HEAD, the index and every tracked or non-ignored file.

    Read-only: never refreshes the index or runs content filters.
    """
    root = Path(run_git(cwd, "rev-parse", "--show-toplevel").strip())
    head = run_git(root, "rev-parse", "-q", "--verify", "HEAD", check=False)
    index: dict[str, str] = {}
    for entry in run_git(root, "ls-files", "-s", "-z").split("\0"):
        meta, sep, rel = entry.partition("\t")
        if sep:
            index[rel] = f"{index.get(rel, '')}{meta};"
    listed = run_git(
        root, "ls-files", "-z", "--cached", "--others", "--exclude-standard"
    ).split("\0")
    linked_dirs: dict[str, str] = {}
    files = {
        rel: _fingerprint(root, rel, linked_dirs) for rel in set(listed) if rel
    }
    return TreeSnapshot(head.strip(), index, files)


def tree_changes(before: TreeSnapshot, after: TreeSnapshot) -> TreeChanges:
    paths = {
        rel
        for rel in before.files.keys() | after.files.keys()
        if before.files.get(rel, _MISSING) != after.files.get(rel, _MISSING)
    }
    paths |= {
        rel
        for rel in before.index.keys() | after.index.keys()
        if before.index.get(rel) != after.index.get(rel)
    }
    return TreeChanges(tuple(sorted(paths)), before.head != after.head)
