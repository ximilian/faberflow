"""SQLite checkpoint persistence (WAL, NORMAL sync, 30s busy timeout)."""

from __future__ import annotations

import fcntl
import os
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver

from faberflow.state import ENUM_TYPES, STATE_TYPES

CONNECTION_TIMEOUT_SECONDS = 30.0
ALLOW_SHARED_STATE_ENV = "FABERFLOW_ALLOW_SHARED_STATE"
# Filesystems that indicate the path is shared with a host across the sandbox
# boundary.
_HOST_SHARE_FSTYPES = {
    "9p",
    "virtiofs",
    "nfs",
    "nfs4",
    "cifs",
    "smb3",
    "vboxsf",
    "shiftfs",
}


class SharedStateError(RuntimeError):
    pass


class ProjectBusyError(RuntimeError):
    pass


def _mount_for(path: Path, mountinfo: str) -> tuple[str, str, str] | None:
    """Return (mount_point, root, fstype) of the deepest mount of `path`."""
    best: tuple[str, str, str] | None = None
    target = path.as_posix()
    for line in mountinfo.splitlines():
        left, sep, right = line.partition(" - ")
        if not sep:
            continue
        fields = left.split()
        if len(fields) < 5:
            continue
        root, mount_point = fields[3], fields[4].replace("\\040", " ")
        fstype = right.split()[0] if right.split() else ""
        inside = target == mount_point or target.startswith(
            mount_point.rstrip("/") + "/"
        )
        if inside and (best is None or len(mount_point) > len(best[0])):
            best = (mount_point, root, fstype)
    return best


def in_container() -> bool:
    return (
        Path("/run/systemd/container").exists()
        or Path("/dev/.lxd-mounts").exists()
    )


def ensure_sandbox_local(
    db_path: Path,
    mountinfo_file: Path = Path("/proc/self/mountinfo"),
    *,
    containerized: bool | None = None,
) -> None:
    """Refuse to place state.db on a host-shared mount.

    Covers container bind mounts and network/virtio shares.
    """
    if (
        os.environ.get(ALLOW_SHARED_STATE_ENV) == "1"
        or not mountinfo_file.is_file()
    ):
        return
    mount = _mount_for(
        db_path.resolve().parent, mountinfo_file.read_text(encoding="utf-8")
    )
    if mount is None:
        return
    mount_point, root, fstype = mount
    containerized = in_container() if containerized is None else containerized
    host_bind = containerized and root != "/" and mount_point != "/"
    if fstype in _HOST_SHARE_FSTYPES or fstype.startswith("fuse") or host_bind:
        raise SharedStateError(
            f"{db_path} resolves onto a host-shared mount "
            f"({mount_point}, fstype={fstype}). "
            "The state database must live inside the sandbox: run "
            "`faberflow bootstrap` on the host "
            "to link it to sandbox-local storage, "
            f"or set {ALLOW_SHARED_STATE_ENV}=1 to override."
        )


def connect(db_path: Path) -> sqlite3.Connection:
    # Resolve symlinks first so WAL/SHM files land next to the real database.
    db_path = db_path.resolve()
    db_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    conn = sqlite3.connect(
        str(db_path),
        timeout=CONNECTION_TIMEOUT_SECONDS,
        check_same_thread=False,
    )
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    return conn


def build_checkpointer(conn: sqlite3.Connection) -> SqliteSaver:
    serde = JsonPlusSerializer(
        allowed_msgpack_modules=[*STATE_TYPES, *ENUM_TYPES]
    )
    saver = SqliteSaver(conn, serde=serde)
    saver.setup()
    return saver


@contextmanager
def open_checkpointer(
    db_path: Path, *, enforce_sandbox: bool = True
) -> Iterator[SqliteSaver]:
    target = db_path.resolve()
    if db_path.is_symlink() and not target.parent.is_dir():
        raise SharedStateError(
            f"{db_path} points to sandbox-local storage "
            f"({target}) that does not exist here. "
            "Run this command inside the workshop sandbox "
            "(`workshop shell <name>`)."
        )
    if enforce_sandbox:
        ensure_sandbox_local(target)
    conn = connect(target)
    try:
        yield build_checkpointer(conn)
    finally:
        conn.close()


@contextmanager
def project_lock(db_path: Path) -> Iterator[None]:
    """Exclusive, non-blocking lease for commands that mutate project state.

    The OS drops the lock when the holding process exits.
    """
    target = db_path.resolve()
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock_file = target.with_name(target.name + ".lock")
    fd = os.open(lock_file, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ProjectBusyError(
                "another faberflow command is modifying this project; "
                "wait for it to finish and retry"
            ) from None
        yield
    finally:
        os.close(fd)


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def list_thread_ids(saver: SqliteSaver, prefix: str = "") -> list[str]:
    with saver.cursor(transaction=False) as cur:
        cur.execute(
            "SELECT DISTINCT thread_id FROM checkpoints "
            "WHERE checkpoint_ns = '' "
            "AND thread_id LIKE ? ESCAPE '\\' ORDER BY thread_id",
            (_escape_like(prefix) + "%",),
        )
        return [row[0] for row in cur.fetchall()]
