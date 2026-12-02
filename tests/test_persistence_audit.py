from __future__ import annotations

import errno
import json
import subprocess
import sys
import threading
from enum import StrEnum
from pathlib import Path

import pytest
from pydantic import BaseModel

from faberflow import operations
from faberflow.audit import INVOCATION, AuditLog
from faberflow.persistence import (
    ProjectBusyError,
    SharedStateError,
    connect,
    ensure_sandbox_local,
    list_thread_ids,
    open_checkpointer,
    project_lock,
)
from faberflow.provider_errors import ProviderRequestError
from faberflow.state import (
    ENUM_TYPES,
    STATE_TYPES,
    Roadblock,
    TaskReviewVerdict,
    TestCase,
    TestPlan,
)

MOUNTINFO = """\
22 1 0:20 / / rw,relatime - ext4 /dev/sda1 rw
40 22 0:50 /home/user/proj /bindmnt rw,relatime - ext4 /dev/sda1 rw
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
        ("/bindmnt/.faberflow/state.db", True, True),
        ("/bindmnt/.faberflow/state.db", False, False),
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
            log.task(f"t{i % 2}", "tool_call", n=j)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert (tmp_path / "logs" / "s1" / "master.jsonl").is_file()
    for task in ("t0", "t1"):
        lines = (
            (tmp_path / "logs" / "s1" / f"task_{task}.jsonl")
            .read_text()
            .splitlines()
        )
        assert len(lines) == 100
        assert all(json.loads(line)["task_id"] == task for line in lines)


OP = "s1:t-add:tdd_build:0"


def _summary(result: str) -> dict:
    return {"summary": result}


def _entry(root: Path) -> dict:
    journal = root / ".git" / operations.JOURNAL_NAME
    return json.loads(journal.read_text())[OP]


class EditingAgent:
    """Writes to the worktree, then fails its first `failures` calls."""

    def __init__(self, root: Path, failures: int = 0) -> None:
        self.root = root
        self.failures = failures
        self.calls = 0

    def __call__(self) -> str:
        self.calls += 1
        (self.root / "partial.py").write_text(f"attempt {self.calls}\n")
        if self.calls <= self.failures:
            raise TimeoutError("provider timed out")
        return "done"


def test_pre_effect_rejection_retries_without_authorization(
    git_repo: Path,
) -> None:
    calls: list[str] = []

    def invoke() -> str:
        calls.append("call")
        if len(calls) == 1:
            raise ProviderRequestError(400, "bad request", effects=False)
        return "done"

    with pytest.raises(ProviderRequestError):
        operations.run_once(git_repo, OP, invoke, _summary)
    entry = operations.entry_of(git_repo, OP)
    assert entry is not None and entry.state == "failed"

    result, _ = operations.run_once(git_repo, OP, invoke, _summary)
    assert result == "done"
    assert len(calls) == 2


def test_interrupted_agent_needs_explicit_retry(git_repo: Path) -> None:
    agent = EditingAgent(git_repo, failures=1)
    with pytest.raises(operations.UncertainOperation) as first:
        operations.run_once(git_repo, OP, agent, _summary)
    assert (first.value.operation, first.value.attempt) == (OP, 1)
    assert "TimeoutError" in str(first.value)
    with pytest.raises(operations.UncertainOperation):
        operations.run_once(git_repo, OP, agent, _summary)
    assert agent.calls == 1
    assert (git_repo / "partial.py").read_text() == "attempt 1\n"

    assert operations.authorize_retry(git_repo, OP, 1)
    assert not operations.authorize_retry(git_repo, OP, 1)  # replayed gate
    assert operations.run_once(git_repo, OP, agent, _summary) == (
        "done",
        {"summary": "done"},
    )
    entry = _entry(git_repo)
    assert (entry["state"], entry["attempt"]) == ("completed", 2)
    assert "TimeoutError" in entry["history"][0]
    assert operations.run_once(git_repo, OP, agent, _summary) == (
        None,
        {"summary": "done"},
    )
    assert agent.calls == 2


def test_stale_authorization_cannot_start_extra_attempts(
    git_repo: Path,
) -> None:
    agent = EditingAgent(git_repo, failures=2)
    with pytest.raises(operations.UncertainOperation):
        operations.run_once(git_repo, OP, agent, _summary)
    operations.authorize_retry(git_repo, OP, 1)
    with pytest.raises(operations.UncertainOperation):
        operations.run_once(git_repo, OP, agent, _summary)
    assert not operations.authorize_retry(git_repo, OP, 1)
    with pytest.raises(operations.UncertainOperation):
        operations.run_once(git_repo, OP, agent, _summary)
    assert agent.calls == 2


@pytest.mark.parametrize(
    ("failing_save", "invoked"), [(1, 0), (2, 1)], ids=["start", "completion"]
)
def test_journal_write_failures_never_repeat_the_agent(
    git_repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    failing_save: int,
    invoked: int,
) -> None:
    agent = EditingAgent(git_repo)
    original = operations._save
    saves: list[Path] = []

    def save(path: Path, entries: dict) -> None:
        saves.append(path)
        if len(saves) == failing_save:
            raise OSError(errno.ENOSPC, "No space left on device")
        original(path, entries)

    monkeypatch.setattr(operations, "_save", save)
    with pytest.raises(OSError):
        operations.run_once(git_repo, OP, agent, _summary)
    assert agent.calls == invoked
    monkeypatch.setattr(operations, "_save", original)
    if invoked:
        with pytest.raises(operations.UncertainOperation):
            operations.run_once(git_repo, OP, agent, _summary)
    else:
        operations.run_once(git_repo, OP, agent, _summary)
    assert agent.calls == 1


@pytest.mark.parametrize(
    "content", ["{not json", '{"op": {"summary": "legacy"}}', "[]"]
)
def test_unreadable_journal_fails_closed(git_repo: Path, content: str) -> None:
    (git_repo / ".git" / operations.JOURNAL_NAME).write_text(content)
    agent = EditingAgent(git_repo)
    with pytest.raises(operations.JournalError):
        operations.run_once(git_repo, OP, agent, _summary)
    assert agent.calls == 0


def test_read_only_attempts_rerun_after_failure(git_repo: Path) -> None:
    agent = EditingAgent(git_repo, failures=1)
    with pytest.raises(TimeoutError):
        operations.run_once(git_repo, OP, agent, _summary, read_only=True)
    _, summary = operations.run_once(
        git_repo, OP, agent, _summary, read_only=True
    )
    assert summary == {"summary": "done"} and agent.calls == 2
    assert _entry(git_repo)["attempt"] == 2


def test_operation_events_trace_every_outcome(git_repo: Path) -> None:
    events: list[tuple[str, dict]] = []

    def audit(event: str, fields: dict) -> None:
        events.append((event, fields))

    agent = EditingAgent(git_repo, failures=1)
    with pytest.raises(operations.UncertainOperation):
        operations.run_once(git_repo, OP, agent, _summary, audit=audit)
    with pytest.raises(operations.UncertainOperation):
        operations.run_once(git_repo, OP, agent, _summary, audit=audit)
    operations.authorize_retry(git_repo, OP, 1)
    operations.run_once(git_repo, OP, agent, _summary, audit=audit)
    operations.run_once(git_repo, OP, agent, _summary, audit=audit)

    assert [e for e, _ in events] == [
        "operation_started",
        "operation_failed",
        "operation_uncertain",
        "operation_started",
        "operation_completed",
        "operation_reused",
    ]
    failed = events[1][1]
    assert failed["operation"] == OP and failed["attempt"] == 1
    assert "TimeoutError: provider timed out" in failed["traceback"]
    assert events[4][1]["result"] == {"summary": "done"}


@pytest.mark.parametrize(
    "value",
    [
        Roadblock(
            kind="environment",
            details="tests/conftest.py imports a removed module",
            attempts="stubbed the import",
        ),
        TaskReviewVerdict(
            approved=False,
            summary="the tests only check that the function exists",
            reasons=["test_capacity asserts `is not None`"],
        ),
        TestPlan(
            task_id="t1",
            cases=[
                TestCase(
                    case_id="T1-capacity",
                    criterion="AC1",
                    given="a sprint",
                    when="computing capacity",
                    then="the overrun counts",
                    expected="130",
                )
            ],
        ),
    ],
)
def test_checkpoint_serde_round_trips_task_channel_values(
    tmp_path: Path, value: object
) -> None:
    """LangGraph serializes each node write per channel, so a bare model
    needs an allow-list entry or it comes back as a plain dict."""
    with open_checkpointer(tmp_path / "state.db") as saver:
        restored = saver.serde.loads_typed(saver.serde.dumps_typed(value))

    assert type(restored) is type(value)
    assert restored == value


def test_every_state_model_and_enum_is_in_the_serde_allow_list() -> None:
    """Guard the allow-list against the next model added to `state.py`."""
    import faberflow.state as state_module

    models = {
        obj
        for obj in vars(state_module).values()
        if isinstance(obj, type)
        and issubclass(obj, BaseModel)
        and obj.__module__ == state_module.__name__
        and not obj.__name__.startswith("_")
    }
    enums = {
        obj
        for obj in vars(state_module).values()
        if isinstance(obj, type)
        and issubclass(obj, StrEnum)
        and obj.__module__ == state_module.__name__
    }

    assert models - set(STATE_TYPES) == set()
    assert enums - set(ENUM_TYPES) == set()


def test_records_are_models_aware_and_carry_the_invocation(
    tmp_path: Path,
) -> None:
    log = AuditLog(tmp_path / "s1")
    log.task(
        "t-add",
        "node_end",
        update={"roadblock": Roadblock(kind="plan", details="ok")},
    )
    (record,) = [
        json.loads(line)
        for line in (tmp_path / "s1" / "task_t-add.jsonl")
        .read_text()
        .splitlines()
    ]
    assert record["invocation"] == INVOCATION
    assert record["update"]["roadblock"]["details"] == "ok"
    assert record["task_id"] == "t-add" and record["event"] == "node_end"
