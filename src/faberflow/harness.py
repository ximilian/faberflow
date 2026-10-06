"""Test harness execution, failure classification and the PhaseRed validation protocol."""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from faberflow.state import TestOutcome, TestResult
from faberflow.traceback_filter import filter_test_output

TARGETS_PLACEHOLDER = "{targets}"

_PY_SUMMARY = re.compile(r"^(FAILED|ERROR) (\S+)(?: - (.*))?$", re.MULTILINE)
_PY_E_LINE = re.compile(r"^E\s+(.*)$", re.MULTILINE)
_PY_COMPILE = re.compile(
    r"\b(SyntaxError|IndentationError|TabError|ImportError|ModuleNotFoundError|NameError)\b|"
    r"has no attribute|cannot import name"
)
_PY_COLLECTION = re.compile(r"ERROR collecting|ImportError while importing|errors? during collection")
_GO_COMPILE = re.compile(
    r"\[build failed\]|\[setup failed\]|^#\s|cannot find package|no required module provides|undefined: |"
    r"syntax error|expected declaration|imported and not used|declared and not used|cannot use ",
    re.MULTILINE,
)


def build_command(template: str, targets: list[str]) -> list[str]:
    argv: list[str] = []
    for token in shlex.split(template):
        if token == TARGETS_PLACEHOLDER:
            argv.extend(targets)
        else:
            argv.append(token)
    return argv


def _classify_python_message(message: str) -> TestOutcome:
    if _PY_COMPILE.search(message):
        return TestOutcome.COMPILATION_ERROR
    if message.startswith(("assert", "AssertionError", "Failed:")) or "AssertionError" in message:
        return TestOutcome.ASSERTION_FAILURE
    if "NotImplementedError" in message:
        return TestOutcome.NOT_IMPLEMENTED
    return TestOutcome.RUNTIME_ERROR


def _aggregate(outcomes: list[TestOutcome]) -> TestOutcome:
    for candidate in (
        TestOutcome.COMPILATION_ERROR,
        TestOutcome.RUNTIME_ERROR,
        TestOutcome.ASSERTION_FAILURE,
        TestOutcome.NOT_IMPLEMENTED,
    ):
        if candidate in outcomes:
            return candidate
    return TestOutcome.RUNTIME_ERROR


def classify_python(exit_code: int, output: str) -> TestOutcome:
    if exit_code == 0:
        return TestOutcome.PASSED
    if exit_code == 5:
        return TestOutcome.NO_TESTS
    if exit_code in (2, 3, 4) or _PY_COLLECTION.search(output):
        return TestOutcome.COMPILATION_ERROR
    summaries = _PY_SUMMARY.findall(output)
    messages = [msg for _, _, msg in summaries if msg] or _PY_E_LINE.findall(output)
    if not messages:
        return TestOutcome.RUNTIME_ERROR
    return _aggregate([_classify_python_message(m.strip()) for m in messages])


def classify_go(exit_code: int, output: str) -> TestOutcome:
    if exit_code == 0:
        has_ok = re.search(r"^ok\s", output, re.MULTILINE)
        return TestOutcome.PASSED if has_ok or "no test files" not in output else TestOutcome.NO_TESTS
    if _GO_COMPILE.search(output):
        return TestOutcome.COMPILATION_ERROR
    panic = re.search(r"^panic: (.*)$", output, re.MULTILINE)
    if panic:
        return TestOutcome.NOT_IMPLEMENTED if "not implemented" in panic.group(1).lower() else TestOutcome.RUNTIME_ERROR
    if "--- FAIL" in output:
        return TestOutcome.ASSERTION_FAILURE
    return TestOutcome.RUNTIME_ERROR


def classify(language: str, exit_code: int, output: str) -> TestOutcome:
    if language == "go":
        return classify_go(exit_code, output)
    return classify_python(exit_code, output)


@dataclass(frozen=True)
class RedVerdict:
    accepted: bool
    reason: str


def evaluate_red(result: TestResult) -> RedVerdict:
    """Two-pass PhaseRed protocol: tests must fail, and fail on assertions (not on broken test code)."""
    match result.outcome:
        case TestOutcome.PASSED:
            return RedVerdict(False, "Tests passed against the stubbed interface; they must fail first.")
        case TestOutcome.NO_TESTS:
            return RedVerdict(False, "No tests were collected; write tests in the declared test files.")
        case TestOutcome.COMPILATION_ERROR:
            return RedVerdict(False, "Test code does not compile/import (syntax error or unresolved symbol).")
        case TestOutcome.RUNTIME_ERROR:
            return RedVerdict(False, "Tests crash with an unexpected runtime error instead of failing an assertion.")
        case TestOutcome.TIMEOUT:
            return RedVerdict(False, "Tests timed out.")
        case TestOutcome.ASSERTION_FAILURE:
            return RedVerdict(True, "Valid red state: assertions fail against the stubs.")
        case TestOutcome.NOT_IMPLEMENTED:
            return RedVerdict(True, "Valid red state: tests reach the not-implemented stubs.")


@dataclass
class TestRunner:
    __test__ = False

    language: str
    command_template: str
    timeout_seconds: int
    token_budget: int

    def run(self, cwd: Path, targets: list[str]) -> TestResult:
        argv = build_command(self.command_template, targets)
        started = time.monotonic()
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "NO_COLOR": "1"}
        try:
            proc = subprocess.run(
                argv, cwd=cwd, capture_output=True, text=True, timeout=self.timeout_seconds, env=env, check=False
            )
            exit_code, raw = proc.returncode, (proc.stdout or "") + (proc.stderr or "")
            outcome = classify(self.language, exit_code, raw)
        except subprocess.TimeoutExpired as exc:
            raw = (exc.stdout or b"").decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            exit_code, outcome = -1, TestOutcome.TIMEOUT
        except FileNotFoundError as exc:
            raw, exit_code, outcome = f"test command not found: {exc}", 127, TestOutcome.COMPILATION_ERROR
        return TestResult(
            command=argv,
            exit_code=exit_code,
            outcome=outcome,
            output=filter_test_output(raw, self.language, cwd, self.token_budget),
            duration_seconds=round(time.monotonic() - started, 3),
        )
