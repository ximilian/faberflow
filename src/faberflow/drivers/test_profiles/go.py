"""Go test-runner output interpretation."""

from __future__ import annotations

import re

from faberflow.drivers.test_profiles.base import ObservedTests, TestProfile
from faberflow.state import TestOutcome

_GO_COMPILE = re.compile(
    r"\[build failed\]|\[setup failed\]|^#\s|cannot find package|"
    r"no required module provides|undefined: |"
    r"syntax error|expected declaration|imported and not used|"
    r"declared and not used|cannot use ",
    re.MULTILINE,
)
# `--- FAIL: TestName (0.00s)`, indented for subtests: `--- FAIL: TestA/sub`.
_GO_FAILED_ID = re.compile(r"^\s*--- FAIL: (\S+)", re.MULTILINE)
_GO_PASSED_ID = re.compile(r"^\s*--- PASS: (\S+)", re.MULTILINE)


class GoTestProfile(TestProfile):
    keep = re.compile(
        r"^(?:\s*--- FAIL|FAIL\b|panic:|# |\s*[\w./-]+_test\.go:\d+|"
        r"\s*[\w./-]+\.go:\d+:\d+:|\s+Error Trace:|"
        r"\s+Error:|\s+Test:|\s+Messages:|\s+expected|\s+actual|"
        r"\s+[\w./-]+\.go:\d+ \+0x|goroutine \d+ \[)"
    )
    noise = re.compile(
        r"/usr/local/go/|/usr/lib/go|/go/pkg/mod/|runtime/|testing/testing\.go"
    )

    def failed_test_ids(self, output: str) -> frozenset[str]:
        return frozenset(_GO_FAILED_ID.findall(output))

    def failed_before_tests(self, exit_code: int, output: str) -> bool:
        # go test can build and run some packages while others fail to build.
        summaries = re.findall(
            r"^(?:ok|FAIL)[ \t]+[^\n]+", output, re.MULTILINE
        )
        return (
            exit_code != 0
            and bool(summaries)
            and all(
                line.startswith("FAIL")
                and line.rstrip().endswith(("[build failed]", "[setup failed]"))
                for line in summaries
            )
            and not self.failed_test_ids(output)
        )

    def observed_tests(self, output: str) -> ObservedTests:
        return ObservedTests(
            passed=set(_GO_PASSED_ID.findall(output)),
            failed=set(_GO_FAILED_ID.findall(output)),
        )

    def classify(self, exit_code: int, output: str) -> TestOutcome:
        if exit_code == 0:
            has_ok = re.search(r"^ok\s", output, re.MULTILINE)
            return (
                TestOutcome.PASSED
                if has_ok or "no test files" not in output
                else TestOutcome.NO_TESTS
            )
        if _GO_COMPILE.search(output):
            return TestOutcome.COMPILATION_ERROR
        panic = re.search(r"^panic: (.*)$", output, re.MULTILINE)
        if panic:
            not_impl = "not implemented" in panic.group(1).lower()
            return (
                TestOutcome.NOT_IMPLEMENTED
                if not_impl
                else TestOutcome.RUNTIME_ERROR
            )
        if "--- FAIL" in output:
            return TestOutcome.ASSERTION_FAILURE
        return TestOutcome.RUNTIME_ERROR
