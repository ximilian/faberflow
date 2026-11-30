"""Bounded subprocess execution for project code (tests, formatters, search).

Runs inside the Workshop sandbox, which is the isolation boundary. This module
only bounds output and runtime, cleans up the process group and passes an
explicit environment; it is not a sandbox for hostile code.
"""

from __future__ import annotations

import contextlib
import os
import selectors
import signal
import subprocess
import threading
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

DEFAULT_MAX_OUTPUT_BYTES = 2 * 1024 * 1024
_KILL_GRACE_SECONDS = 2.0
# How long to wait for pipe EOF after the main process exited; descendants
# that keep the pipes open are then terminated with the group.
_EOF_GRACE_SECONDS = 1.0
_READ_CHUNK = 65536

# Variables a toolchain needs; everything else (provider keys, SSH agents,
# cloud credentials, loader/interpreter injection) is dropped by default.
SAFE_ENV = frozenset(
    {
        "PATH",
        "HOME",
        "USER",
        "LOGNAME",
        "SHELL",
        "LANG",
        "LANGUAGE",
        "LC_ALL",
        "LC_CTYPE",
        "TERM",
        "TZ",
        "TMPDIR",
        "XDG_CACHE_HOME",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "VIRTUAL_ENV",
        "UV_CACHE_DIR",
        "UV_PYTHON",
        "GOPATH",
        "GOROOT",
        "GOCACHE",
        "GOMODCACHE",
        "GOFLAGS",
        "GOPROXY",
        "GOPRIVATE",
        "GONOSUMDB",
        "GOTOOLCHAIN",
        "CGO_ENABLED",
        "JAVA_HOME",
        "ANDROID_HOME",
        "ANDROID_SDK_ROOT",
        "ANDROID_USER_HOME",
        "GRADLE_USER_HOME",
        "GRADLE_OPTS",
    }
)


def child_env(
    extra_names: Iterable[str] = (),
    overrides: Mapping[str, str] | None = None,
    source: Mapping[str, str] | None = None,
) -> dict[str, str]:
    source = os.environ if source is None else source
    names = SAFE_ENV | set(extra_names)
    env = {k: v for k, v in source.items() if k in names}
    env.update(overrides or {})
    return env


@dataclass(frozen=True)
class ProcessResult:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False
    output_limited: bool = False
    duration_seconds: float = 0.0

    @property
    def output(self) -> str:
        return self.stdout + self.stderr


def _kill_group(proc: subprocess.Popen[bytes]) -> None:
    """SIGTERM the whole group, then SIGKILL any stragglers and reap."""
    with contextlib.suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGTERM)
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=_KILL_GRACE_SECONDS)
    with contextlib.suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGKILL)
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=_KILL_GRACE_SECONDS)


def _feed(proc: subprocess.Popen[bytes], data: bytes) -> None:
    assert proc.stdin is not None
    with contextlib.suppress(OSError):
        proc.stdin.write(data)
    with contextlib.suppress(OSError):
        proc.stdin.close()


def run_bounded(
    argv: list[str],
    cwd: Path | None,
    *,
    timeout: float,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
    env: Mapping[str, str] | None = None,
    stdin: str | None = None,
) -> ProcessResult:
    """Run `argv` with a deadline and a combined stdout+stderr byte ceiling.

    Raises FileNotFoundError if the executable does not exist.
    """
    started = time.monotonic()
    proc = subprocess.Popen(
        argv,
        cwd=cwd,
        stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=dict(env) if env is not None else child_env(),
        start_new_session=True,
        close_fds=True,
    )
    feeder = None
    selector: selectors.BaseSelector | None = None
    assert proc.stdout is not None and proc.stderr is not None
    buffers = {
        proc.stdout.fileno(): bytearray(),
        proc.stderr.fileno(): bytearray(),
    }
    deadline = started + timeout
    exited_at: float | None = None
    timed_out = limited = False
    total = 0
    try:
        if stdin is not None:
            feeder = threading.Thread(
                target=_feed,
                args=(proc, stdin.encode("utf-8")),
                daemon=True,
            )
            feeder.start()
        selector = selectors.DefaultSelector()
        for stream in (proc.stdout, proc.stderr):
            selector.register(stream, selectors.EVENT_READ)
        while selector.get_map():
            now = time.monotonic()
            if now >= deadline:
                timed_out = True
                break
            if exited_at is None and proc.poll() is not None:
                exited_at = now
            if exited_at is not None and now - exited_at > _EOF_GRACE_SECONDS:
                break
            for key, _ in selector.select(min(0.2, deadline - now)):
                chunk = os.read(key.fd, _READ_CHUNK)
                if not chunk:
                    selector.unregister(key.fileobj)
                    continue
                room = max_output_bytes - total
                buffers[key.fd] += chunk[:room]
                total += min(len(chunk), room)
                if len(chunk) > room:
                    limited = True
                    break
            if limited:
                break
    finally:
        if selector is not None:
            selector.close()
        _kill_group(proc)
        for stream in (proc.stdout, proc.stderr):
            stream.close()
        if feeder is not None:
            feeder.join(timeout=_KILL_GRACE_SECONDS)
        elif proc.stdin is not None:
            proc.stdin.close()
    returncode = proc.returncode if proc.returncode is not None else -9
    out, err = (bytes(b) for b in buffers.values())
    return ProcessResult(
        returncode=-1 if timed_out else returncode,
        stdout=out.decode("utf-8", errors="replace"),
        stderr=err.decode("utf-8", errors="replace"),
        timed_out=timed_out,
        output_limited=limited,
        duration_seconds=round(time.monotonic() - started, 3),
    )
