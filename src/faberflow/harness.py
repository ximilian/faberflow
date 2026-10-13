"""Test harness execution, failure classification and PhaseRed validation."""

from __future__ import annotations

import os
import shlex
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from faberflow.drivers.test_profiles import TestProfile
from faberflow.state import TestOutcome, TestResult
from faberflow.traceback_filter import filter_test_output

TARGETS_PLACEHOLDER = "{targets}"


def build_command(template: str, targets: list[str]) -> list[str]:
    argv: list[str] = []
    for token in shlex.split(template):
        if token == TARGETS_PLACEHOLDER:
            argv.extend(targets)
        else:
            argv.append(token)
    return argv


@dataclass(frozen=True)
class RedVerdict:
    accepted: bool
    reason: str


def evaluate_red(result: TestResult) -> RedVerdict:
    """Two-pass PhaseRed protocol: tests must fail on assertions.

    Failures from broken test code do not count.
    """
    match result.outcome:
        case TestOutcome.PASSED:
            return RedVerdict(
                False,
                "Tests passed against the stubbed interface; "
                "they must fail first.",
            )
        case TestOutcome.NO_TESTS:
            return RedVerdict(
                False,
                "No tests were collected; "
                "write tests in the declared test files.",
            )
        case TestOutcome.COMPILATION_ERROR:
            return RedVerdict(
                False,
                "Test code does not compile/import "
                "(syntax error or unresolved symbol).",
            )
        case TestOutcome.RUNTIME_ERROR:
            return RedVerdict(
                False,
                "Tests crash with an unexpected runtime error "
                "instead of failing an assertion.",
            )
        case TestOutcome.TIMEOUT:
            return RedVerdict(False, "Tests timed out.")
        case TestOutcome.ASSERTION_FAILURE:
            return RedVerdict(
                True, "Valid red state: assertions fail against the stubs."
            )
        case TestOutcome.NOT_IMPLEMENTED:
            return RedVerdict(
                True, "Valid red state: tests reach the not-implemented stubs."
            )


@dataclass
class TestRunner:
    __test__ = False

    profile: TestProfile
    command_template: str
    timeout_seconds: int
    token_budget: int

    def run(self, cwd: Path, targets: list[str]) -> TestResult:
        argv = build_command(self.command_template, targets)
        started = time.monotonic()
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "NO_COLOR": "1"}
        try:
            proc = subprocess.run(
                argv,
                cwd=cwd,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
                env=env,
                check=False,
            )
            exit_code, raw = (
                proc.returncode,
                (proc.stdout or "") + (proc.stderr or ""),
            )
            outcome = self.profile.classify(exit_code, raw)
        except subprocess.TimeoutExpired as exc:
            raw = (
                (exc.stdout or b"").decode(errors="replace")
                if isinstance(exc.stdout, bytes)
                else (exc.stdout or "")
            )
            exit_code, outcome = -1, TestOutcome.TIMEOUT
        except FileNotFoundError as exc:
            raw, exit_code, outcome = (
                f"test command not found: {exc}",
                127,
                TestOutcome.COMPILATION_ERROR,
            )
        return TestResult(
            command=argv,
            exit_code=exit_code,
            outcome=outcome,
            output=filter_test_output(
                raw, self.profile, cwd, self.token_budget
            ),
            duration_seconds=round(time.monotonic() - started, 3),
        )
