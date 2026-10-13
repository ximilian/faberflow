from __future__ import annotations

import json
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from faberflow.audit import AuditLog
from faberflow.persistence import (
    ProjectBusyError,
    SharedStateError,
    connect,
    ensure_sandbox_local,
    list_thread_ids,
    open_checkpointer,
    project_lock,
)

MOUNTINFO = """\
22 1 0:20 / / rw,relatime - ext4 /dev/sda1 rw
40 22 0:50 /home/user/proj /project rw,relatime - ext4 /dev/sda1 rw
41 22 0:51 / /mnt/share rw - virtiofs share rw
42 22 0:52 / /home rw - btrfs /dev/sda2 rw
"""


def test_connection_pragmas(tmp_path: Path) -> None:
    conn = connect(tmp_path / "state.db")
    try:
        assert conn.execute("PRAGMA journal_mode;").fetchone()[0] == "wal"
        assert conn.execute("PRAGMA synchronous;").fetchone()[0] == 1  # NORMAL
    finally:
        conn.close()


def test_connect_resolves_symlinks(tmp_path: Path) -> None:
    real = tmp_path / "sandbox" / "state.db"
    real.parent.mkdir()
    link = tmp_path / "proj" / ".faberflow" / "state.db"
    link.parent.mkdir(parents=True)
    link.symlink_to(real)
    connect(link).close()
    assert real.exists()


def test_dangling_symlink_means_wrong_side_of_boundary(tmp_path: Path) -> None:
    link = tmp_path / "state.db"
    link.symlink_to(tmp_path / "missing-dir" / "state.db")
    with (
        pytest.raises(SharedStateError, match="inside the workshop sandbox"),
        open_checkpointer(link),
    ):
        pass


@pytest.mark.parametrize(
    ("path", "containerized", "rejected"),
    [
        ("/project/.faberflow/state.db", True, True),
        ("/project/.faberflow/state.db", False, False),
        ("/mnt/share/x/state.db", False, True),
        ("/home/user/.faberflow/state.db", True, False),
        ("/var/lib/state.db", True, False),
    ],
)
def test_sandbox_mount_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    containerized: bool,
    rejected: bool,
) -> None:
    monkeypatch.delenv("FABERFLOW_ALLOW_SHARED_STATE", raising=False)
    info = tmp_path / "mountinfo"
    info.write_text(MOUNTINFO)
    if rejected:
        with pytest.raises(SharedStateError):
            ensure_sandbox_local(Path(path), info, containerized=containerized)
    else:
        ensure_sandbox_local(Path(path), info, containerized=containerized)


@pytest.mark.parametrize("link_on_share", [True, False])
def test_mount_guard_checks_symlink_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, link_on_share: bool
) -> None:
    monkeypatch.delenv("FABERFLOW_ALLOW_SHARED_STATE", raising=False)
    shared, local = tmp_path / "shared", tmp_path / "local"
    shared.mkdir()
    local.mkdir()
    link_dir, target_dir = (shared, local) if link_on_share else (local, shared)
    link = link_dir / "state.db"
    link.symlink_to(target_dir / "real.db")
    info = tmp_path / "mountinfo"
    info.write_text(
        "1 0 8:1 / / rw - ext4 /dev/x rw\n"
        f"2 1 0:1 / {shared} rw - virtiofs share rw\n"
    )
    if link_on_share:
        ensure_sandbox_local(link, info, containerized=True)
    else:
        with pytest.raises(SharedStateError):
            ensure_sandbox_local(link, info, containerized=True)


_HOLD_LOCK = """
import sys, time
from pathlib import Path
from faberflow.persistence import project_lock
with project_lock(Path(sys.argv[1])):
    print("locked", flush=True)
    time.sleep(60)
"""


def test_project_lock_excludes_other_processes(tmp_path: Path) -> None:
    db = tmp_path / "state.db"
    holder = subprocess.Popen(
        [sys.executable, "-c", _HOLD_LOCK, str(db)],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout is not None
        assert holder.stdout.readline().strip() == "locked"
        with pytest.raises(ProjectBusyError), project_lock(db):
            pass
    finally:
        holder.kill()
        holder.wait()
    with project_lock(db):
        pass  # released when the holding process died


def test_list_thread_ids_escapes_like(tmp_path: Path) -> None:
    with open_checkpointer(tmp_path / "state.db") as saver:
        saver.conn.executemany(
            "INSERT INTO checkpoints(thread_id, checkpoint_ns, checkpoint_id) VALUES (?, '', ?)",
            [
                ("s_1:task:a", "1"),
                ("s_1:task:b", "1"),
                ("sX1:task:c", "1"),
                ("s_1", "1"),
            ],
        )
        assert list_thread_ids(saver, "s_1:task:") == [
            "s_1:task:a",
            "s_1:task:b",
        ]


def test_audit_log_files_and_concurrency(tmp_path: Path) -> None:
    log = AuditLog(tmp_path / "logs" / "s1")
    log.master("node_start", node="x")

    def worker(i: int) -> None:
        for j in range(50):
            log.task("phase_green", f"t{i % 2}", "tool_call", n=j)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert (tmp_path / "logs" / "s1" / "master.jsonl").is_file()
    for task in ("t0", "t1"):
        lines = (
            (tmp_path / "logs" / "s1" / f"phase_green_{task}.jsonl")
            .read_text()
            .splitlines()
        )
        assert len(lines) == 100
        assert all(json.loads(line)["task_id"] == task for line in lines)
