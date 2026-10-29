"""Test harness execution, failure classification and PhaseRed validation."""

from __future__ import annotations

import errno
import hashlib
import re
import shlex
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Protocol

from faberflow import git
from faberflow.audit import Activity, AuditHook
from faberflow.drivers.test_profiles import TestProfile
from faberflow.execution import (
    DEFAULT_MAX_OUTPUT_BYTES,
    child_env,
    run_bounded,
)
from faberflow.state import RecoveryKind, TestOutcome, TestResult
from faberflow.traceback_filter import filter_test_output

TARGETS_PLACEHOLDER = "{targets}"


def build_command(template: str, targets: list[str]) -> list[str]:
    try:
        tokens = shlex.split(template)
    except ValueError as exc:
        raise ValueError(f"test_command cannot be parsed: {exc}") from None
    if not tokens or tokens[0] == TARGETS_PLACEHOLDER:
        raise ValueError("test_command must start with an executable")
    argv: list[str] = []
    for token in tokens:
        if token == TARGETS_PLACEHOLDER:
            argv.extend(targets)
        else:
            argv.append(token)
    return argv


@dataclass(frozen=True)
class RedVerdict:
    accepted: bool
    reason: str


_FIRST_E_LINE = re.compile(r"^E\s+(.+)$", re.MULTILINE)
_UNDEFINED_NAME = re.compile(r"NameError: name '([^']+)' is not defined")
_TEST_LOCATION = re.compile(r"^(\S+\.py):(\d+):", re.MULTILINE)


def undefined_name_detail(result: TestResult) -> str:
    """Name the missing symbol and where it is used, for the red verdict.

    A bare "does not compile" leaves the agent guessing which of its imports
    is wrong, which is how a single missing import costs a whole retry budget.
    """
    match = _UNDEFINED_NAME.search(result.output)
    if match is None:
        return ""
    detail = f"undefined name '{match.group(1)}'"
    location = _TEST_LOCATION.search(result.output)
    if location is not None:
        detail += f" at {location.group(1)}:{location.group(2)}"
    return detail


def failed_test_ids(result: TestResult, profile: TestProfile) -> frozenset[str]:
    """Ids of the tests this run reported as failing.

    Reads the unfiltered output when it is still attached: the filtered text
    is token-capped, and a capped suite can lose failing ids from the middle.
    `run_guarded` strips `raw_output` before the result reaches state, so
    anything that needs the complete set must run first (see `run_guarded`).
    """
    return profile.failed_test_ids(result.raw_output or result.output)


def failure_signature(result: TestResult, profile: TestProfile) -> str:
    """A stable digest of *which* tests failed and *how*.

    Two attempts with the same signature and no edits in between mean the
    implementation and the tests disagree, not that the agent needs another
    try. Only the failing test ids and the first assertion line are used, so
    incidental output (timings, paths, unrelated warnings) cannot mask a
    repeat.
    """
    if result.outcome is TestOutcome.PASSED:
        return ""
    tests = sorted(profile.failed_test_ids(result.output))
    first_e = _FIRST_E_LINE.search(result.output)
    detail = first_e.group(1).strip() if first_e else ""
    payload = "\n".join([result.outcome.value, *tests, detail])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def foreign_stubs(
    result: TestResult,
    profile: TestProfile,
    owned: Iterable[str],
    contract_modules: Iterable[str],
) -> list[str]:
    """Contracted modules of other tasks whose stubs the failures reached.

    The task cannot implement them, so such a red state can never go green.
    """
    reached = profile.not_implemented_sources(result.output)
    return sorted((reached & set(contract_modules)) - set(owned))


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
        case TestOutcome.UNDEFINED_NAME:
            detail = undefined_name_detail(result)
            return RedVerdict(
                False,
                "Test code references a name it never imported"
                f" ({detail or 'NameError'}); add the missing import to the "
                "test file. Every other failure in the run is ignored until "
                "this is fixed.",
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
        except OSError as exc:
            name = errno.errorcode.get(exc.errno or 0, type(exc).__name__)
            return TestResult(
                command=argv,
                exit_code=127 if exc.errno == errno.ENOENT else 126,
                outcome=TestOutcome.INFRA_ERROR,
                output=f"test command could not start in {cwd} ({name}): {exc}",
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
            raw_output=raw,
        )


class TestExecutor(Protocol):
    def run(self, cwd: Path, targets: list[str]) -> TestResult: ...


@dataclass(frozen=True)
class GuardedResult:
    result: TestResult
    changes: git.TreeChanges

    def pause(self) -> tuple[RecoveryKind, str] | None:
        """Why this run cannot judge the code, if it cannot."""
        if self.changes:
            return RecoveryKind.TEST_MUTATION, (
                "The test run changed the repository it was verifying "
                f"({self.changes.describe()}). Inspect and restore the "
                "candidate, then resume to re-verify."
            )
        if self.result.outcome is TestOutcome.INFRA_ERROR:
            return RecoveryKind.INFRA, (
                f"Test command could not run: {self.result.output}\n"
                "Fix the environment or language.test_command, then resume "
                "to re-verify."
            )
        return None


def _uninspectable(
    cwd: Path, exc: Exception, ran: TestResult | None = None
) -> TestResult:
    output = f"cannot inspect worktree {cwd}: {exc}"
    return TestResult(
        command=ran.command if ran else [],
        exit_code=ran.exit_code if ran else -1,
        outcome=TestOutcome.INFRA_ERROR,
        output=f"{output}\n\n{ran.output}" if ran else output,
        raw_output=ran.raw_output if ran else "",
    )


def run_guarded(
    executor: TestExecutor,
    cwd: Path,
    targets: list[str],
    audit: AuditHook | None = None,
) -> GuardedResult:
    """Run tests and report the persistent repository changes they made."""
    guarded = _run_guarded(executor, cwd, targets)
    result = guarded.result
    if audit is not None:
        audit(
            "test_run",
            {
                "cwd": str(cwd),
                "targets": targets,
                "command": result.command,
                "exit_code": result.exit_code,
                "outcome": result.outcome,
                "duration_seconds": result.duration_seconds,
                "output": result.output,
                "raw_output": result.raw_output,
                "tree_changes": guarded.changes.describe(),
                "activity": Activity(detail=f"🧪 Tests: {result.outcome}"),
            },
        )
    if result.raw_output:
        result = result.model_copy(update={"raw_output": ""})
        guarded = replace(guarded, result=result)
    return guarded


def _run_guarded(
    executor: TestExecutor, cwd: Path, targets: list[str]
) -> GuardedResult:
    try:
        before = git.snapshot_tree(cwd)
    except (git.GitError, OSError) as exc:
        return GuardedResult(_uninspectable(cwd, exc), git.TreeChanges())
    result = executor.run(cwd, targets)
    try:
        after = git.snapshot_tree(cwd)
    except (git.GitError, OSError) as exc:
        return GuardedResult(
            _uninspectable(cwd, exc, result), git.TreeChanges()
        )
    return GuardedResult(result, git.tree_changes(before, after))
