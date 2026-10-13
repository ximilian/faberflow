"""Test harness execution, failure classification and PhaseRed validation."""

from __future__ import annotations

import shlex
from dataclasses import dataclass, field
from pathlib import Path

from faberflow.drivers.test_profiles import TestProfile
from faberflow.execution import (
    DEFAULT_MAX_OUTPUT_BYTES,
    child_env,
    run_bounded,
)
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
        case TestOutcome.OUTPUT_LIMIT:
            return RedVerdict(False, "Tests exceeded the output limit.")
        case TestOutcome.INFRA_ERROR:
            return RedVerdict(False, "The test command could not run.")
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
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES
    pass_env: tuple[str, ...] = field(default_factory=tuple)

    def run(self, cwd: Path, targets: list[str]) -> TestResult:
        argv = build_command(self.command_template, targets)
        env = child_env(
            self.pass_env,
            {"PYTHONDONTWRITEBYTECODE": "1", "NO_COLOR": "1"},
        )
        try:
            proc = run_bounded(
                argv,
                cwd,
                timeout=self.timeout_seconds,
                max_output_bytes=self.max_output_bytes,
                env=env,
            )
        except (FileNotFoundError, PermissionError) as exc:
            return TestResult(
                command=argv,
                exit_code=127,
                outcome=TestOutcome.INFRA_ERROR,
                output=f"test command could not start: {exc}",
            )
        raw = proc.output
        if proc.timed_out:
            outcome = TestOutcome.TIMEOUT
        elif proc.output_limited:
            outcome = TestOutcome.OUTPUT_LIMIT
            raw += f"\n[output exceeded {self.max_output_bytes} bytes]"
        else:
            outcome = self.profile.classify(proc.returncode, raw)
        return TestResult(
            command=argv,
            exit_code=proc.returncode,
            outcome=outcome,
            output=filter_test_output(
                raw, self.profile, cwd, self.token_budget
            ),
            duration_seconds=proc.duration_seconds,
        )
