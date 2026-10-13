from __future__ import annotations

import errno
import os
import selectors
import shlex
import subprocess
import sys
import time
from pathlib import Path

import pytest

from faberflow.execution import child_env, run_bounded


def _py(code: str) -> list[str]:
    return [sys.executable, "-c", code]


def test_streams_are_captured_separately() -> None:
    result = run_bounded(
        _py("import sys; print('out'); print('err', file=sys.stderr)"),
        None,
        timeout=30,
    )
    assert result.returncode == 0
    assert result.stdout == "out\n" and result.stderr == "err\n"


def test_stdin_round_trip() -> None:
    data = "x" * 500_000
    result = run_bounded(
        _py("import sys; sys.stdout.write(sys.stdin.read())"),
        None,
        timeout=30,
        stdin=data,
    )
    assert result.stdout == data


def test_flooding_both_pipes_is_bounded() -> None:
    code = (
        "import sys\n"
        "while True:\n"
        "    sys.stdout.write('o' * 4096); sys.stderr.write('e' * 4096)"
    )
    started = time.monotonic()
    result = run_bounded(_py(code), None, timeout=30, max_output_bytes=50_000)
    assert result.output_limited and not result.timed_out
    assert len(result.stdout) + len(result.stderr) <= 50_000
    assert time.monotonic() - started < 15


def test_invalid_bytes_are_replaced() -> None:
    result = run_bounded(
        _py("import sys; sys.stdout.buffer.write(b'ok \\xff\\xfe')"),
        None,
        timeout=30,
    )
    assert result.stdout.startswith("ok ")
    assert "\ufffd" in result.stdout


def test_timeout_kills_the_process_group(tmp_path: Path) -> None:
    marker = tmp_path / "survived"
    child = f"import time; time.sleep(3); open({str(marker)!r}, 'w').write('x')"
    parent = (
        "import subprocess, sys, time; "
        f"subprocess.Popen([sys.executable, '-c', {child!r}]); time.sleep(60)"
    )
    result = run_bounded(_py(parent), None, timeout=1)
    assert result.timed_out
    time.sleep(4)
    assert not marker.exists()


def test_background_child_holding_pipes_does_not_hang() -> None:
    code = (
        "import subprocess, sys; "
        "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])"
    )
    started = time.monotonic()
    result = run_bounded(_py(code), None, timeout=30)
    assert result.returncode == 0 and not result.timed_out
    assert time.monotonic() - started < 10


def test_inherited_descriptors_are_closed(tmp_path: Path) -> None:
    read_fd, write_fd = os.pipe()
    os.set_inheritable(write_fd, True)
    try:
        code = f"import os; os.write({write_fd}, b'leak')"
        result = run_bounded(_py(code), None, timeout=30)
        assert result.returncode != 0
        assert "Bad file descriptor" in result.stderr
    finally:
        os.close(read_fd)
        os.close(write_fd)


def test_child_env_is_an_allowlist() -> None:
    source = {
        "PATH": "/bin",
        "HOME": "/home/x",
        "OPENAI_API_KEY": "secret",
        "SSH_AUTH_SOCK": "/tmp/agent",
        "LD_PRELOAD": "/tmp/evil.so",
        "PYTHONPATH": "/tmp/inject",
        "EXTRA": "1",
    }
    env = child_env(["EXTRA"], {"NO_COLOR": "1"}, source)
    assert env == {
        "PATH": "/bin",
        "HOME": "/home/x",
        "EXTRA": "1",
        "NO_COLOR": "1",
    }


def test_missing_executable_raises() -> None:
    try:
        run_bounded(["definitely-not-a-binary-xyz"], None, timeout=5)
    except FileNotFoundError:
        return
    raise AssertionError("expected FileNotFoundError")


def test_setup_failure_after_spawn_reaps_the_child(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spawned: list[subprocess.Popen[bytes]] = []
    real_popen = subprocess.Popen

    def recording(*args, **kwargs):
        proc = real_popen(*args, **kwargs)
        spawned.append(proc)
        return proc

    def exhausted() -> None:
        raise OSError(errno.EMFILE, os.strerror(errno.EMFILE))

    monkeypatch.setattr(subprocess, "Popen", recording)
    monkeypatch.setattr(selectors, "DefaultSelector", exhausted)
    with pytest.raises(OSError):
        run_bounded(_py("import time; time.sleep(60)"), None, timeout=30)
    assert spawned and spawned[0].poll() is not None
    assert spawned[0].stdout is not None and spawned[0].stdout.closed


def test_shell_metacharacters_are_not_interpreted(tmp_path: Path) -> None:
    marker = tmp_path / "pwned"
    arg = f"; touch {shlex.quote(str(marker))}"
    result = run_bounded(
        [*_py("import sys; print(sys.argv[1])"), arg], None, timeout=30
    )
    assert result.stdout.strip() == arg and not marker.exists()
