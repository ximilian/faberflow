"""Python (pytest) test-runner output interpretation."""

from __future__ import annotations

import re

from faberflow.drivers.test_profiles.base import ObservedTests, TestProfile
from faberflow.state import TestOutcome

_PY_SUMMARY = re.compile(r"^(FAILED|ERROR) (\S+)(?: - (.*))?$", re.MULTILINE)
# Prefix match, not the full `_PY_SUMMARY` line: pytest truncates the summary
# in `-q` mode ("FAILED tests/x.py::y - Not...") and the id up to the first
# space is always intact. Collection errors are reported as ERROR lines, so
# they are ids too: a suite that fails to import is not "no failures".
_PY_FAILED_ID = re.compile(r"^(?:FAILED|ERROR) (\S+)", re.MULTILINE)
# The source tag belongs to the function, not an individual parameter ID.
_NODE = r"(?P<node>.+?\.py::[\w.:]+)(?:\[.*\])?"
_NAMED_SUMMARY = re.compile(rf"^(?P<status>PASSED|FAILED) {_NODE}(?: - .*)?$")
_NAMED_PROGRESS = re.compile(
    rf"^{_NODE}\s+(?P<status>PASSED|FAILED)(?:\s+\[\s*\d+%\])?$"
)
_PY_E_LINE = re.compile(r"^E\s+(.*)$", re.MULTILINE)
_PY_COMPILE = re.compile(
    r"\b(SyntaxError|IndentationError|TabError|ImportError|ModuleNotFoundError)\b|"
    r"has no attribute|cannot import name"
)
# A NameError means the test file references a name it never imported. The
# module still parses and every other test may be a valid red failure, so it
# must not be aggregated into COMPILATION_ERROR: one missing import would
# otherwise reject an entire otherwise-valid red state.
_PY_UNDEFINED_NAME = re.compile(r"\bNameError\b")
_PY_COLLECTION = re.compile(
    r"ERROR collecting|ImportError while importing|errors? during collection"
)
# The toolchain failed before any test ran: fix the environment, not the code.
# Anchored to the start so a test's own captured output cannot match.
_PY_INFRA = re.compile(
    r"\A(?:\s*\n|warning: .*\n)*"
    r"(?:\S*python[\d.]*: (?:No module named \S*pytest\S*|can't open file)"
    r"|error: (?:Failed to |No solution found|No `pyproject\.toml`))"
)


def _classify_python_message(message: str) -> TestOutcome:
    if _PY_COMPILE.search(message):
        return TestOutcome.COMPILATION_ERROR
    if _PY_UNDEFINED_NAME.search(message):
        return TestOutcome.UNDEFINED_NAME
    if (
        message.startswith(("assert", "AssertionError", "Failed:"))
        or "AssertionError" in message
    ):
        return TestOutcome.ASSERTION_FAILURE
    if "NotImplementedError" in message:
        return TestOutcome.NOT_IMPLEMENTED
    return TestOutcome.RUNTIME_ERROR


def _e_line_headlines(output: str) -> list[str]:
    """First `E` line of each block; later ones are explanations or diffs."""
    heads: list[str] = []
    previous_was_e = False
    for line in output.splitlines():
        match = _PY_E_LINE.match(line)
        if match and not previous_was_e:
            heads.append(match.group(1).strip())
        previous_was_e = match is not None
    return heads


def _is_truncated_summary(message: str) -> bool:
    return message.endswith(("...", "…")) and (
        _classify_python_message(message) is TestOutcome.RUNTIME_ERROR
    )


def _aggregate(outcomes: list[TestOutcome]) -> TestOutcome:
    for candidate in (
        TestOutcome.COMPILATION_ERROR,
        TestOutcome.UNDEFINED_NAME,
        TestOutcome.RUNTIME_ERROR,
        TestOutcome.ASSERTION_FAILURE,
        TestOutcome.NOT_IMPLEMENTED,
    ):
        if candidate in outcomes:
            return candidate
    return TestOutcome.RUNTIME_ERROR


class PythonTestProfile(TestProfile):
    keep = re.compile(
        r"^(?:E\s{2,}|>\s|_{3,}|={3,}|FAILED |ERROR |[\w./-]+\.py:\d+:|"
        r"ImportError|ModuleNotFoundError|NameError|"
        r"SyntaxError|IndentationError|\s+File \"|\w+Error:|\w+Exception:|"
        r"Traceback|.*short test summary)"
    )
    noise = re.compile(
        r"site-packages|dist-packages|/lib/python\d|<frozen |_pytest/|pluggy/"
    )

    def failed_test_ids(self, output: str) -> frozenset[str]:
        return frozenset(_PY_FAILED_ID.findall(output))

    def failed_before_tests(self, exit_code: int, output: str) -> bool:
        # Exit 1 includes ordinary assertion failures, even if -rN and
        # --tb=no suppress every node ID. Exit 2 alone may mean Ctrl-C.
        if exit_code == 4:
            return bool(
                re.search(
                    r"^ImportError while loading conftest ",
                    output,
                    re.MULTILINE,
                )
            )
        return (
            exit_code == 2
            and bool(_PY_COLLECTION.search(output))
            and not self.failed_test_ids(output)
        )

    def observed_tests(self, output: str) -> ObservedTests:
        observed = ObservedTests()
        for line in output.splitlines():
            match = _NAMED_SUMMARY.fullmatch(line) or _NAMED_PROGRESS.fullmatch(
                line.rstrip()
            )
            if match:
                ids = (
                    observed.passed
                    if match["status"] == "PASSED"
                    else observed.failed
                )
                ids.add(match["node"])
        return observed

    def classify(self, exit_code: int, output: str) -> TestOutcome:
        if exit_code == 0:
            return TestOutcome.PASSED
        if _PY_INFRA.search(output):
            return TestOutcome.INFRA_ERROR
        if exit_code == 5:
            return TestOutcome.NO_TESTS
        if exit_code in (2, 3, 4) or _PY_COLLECTION.search(output):
            return TestOutcome.COMPILATION_ERROR
        summaries = _PY_SUMMARY.findall(output)
        summary_msgs = [
            msg.strip()
            for _, _, msg in summaries
            if msg and not _is_truncated_summary(msg.strip())
        ]
        incomplete = any(
            not msg or _is_truncated_summary(msg.strip())
            for _, _, msg in summaries
        )
        e_msgs = (
            _e_line_headlines(output) if not summary_msgs or incomplete else []
        )
        messages = summary_msgs + e_msgs
        if not messages:
            return TestOutcome.RUNTIME_ERROR
        return _aggregate([_classify_python_message(m) for m in messages])
