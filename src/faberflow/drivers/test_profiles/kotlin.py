"""Kotlin (Gradle/JUnit) test-runner output interpretation.

The harness only sees the console of `./gradlew`. Gradle prints failing tests
as `Class > method FAILED` followed by an indented exception line. Individual
passes are visible only when test logging enables them; task outcomes such
as `NO-SOURCE` describe the suite, not a particular test.
"""

from __future__ import annotations

import re

from faberflow.drivers.test_profiles.base import ObservedTests, TestProfile
from faberflow.state import TestOutcome

# `com.x.FooTest > method(arg)[1] FAILED`; the exception follows, indented.
_TEST_LINE = re.compile(
    r"^(?P<cls>\S[^\n]*?) > (?P<name>.+?) (?P<status>FAILED|PASSED)$"
)
_TASK_LINE = re.compile(r"^> Task (?P<path>\S+)(?: (?P<status>[A-Z-]+))?$")
_FAILED_COMPILE_TASK = re.compile(
    r"^Execution failed for task '[^']*:compile\w*'|"
    r"^> Task \S*:compile\w* FAILED$",
    re.MULTILINE,
)
_COMPILE = re.compile(
    r"^e: file:|^error: |Compilation error|Unresolved reference|"
    + _FAILED_COMPILE_TASK.pattern,
    re.MULTILINE,
)
# Kotlin's own retry notice, printed as an `e:` line (even on builds that
# succeed) when its compile daemon dies on startup; Kotlin then compiles
# in-process. It says nothing about the code or the environment, so it is
# neither infra evidence (it once turned ordinary compile errors into infra
# pauses) nor useful to the builder.
_DAEMON_RETRY = re.compile(
    r"The daemon has terminated unexpectedly on startup attempt #\d+"
)
# The toolchain failed before or around the tests: fix the environment.
_INFRA = re.compile(
    r"SDK location not found|ANDROID_HOME|"
    r"Failed to install the following Android SDK packages|"
    r"licen[cs]es? .*not accepted|"
    r"JAVA_HOME is not set|Could not determine java version|"
    r"Unsupported class file major version|"
    r"Could not (?:resolve|GET|HEAD|download)|No cached version|"
    r"Could not install Gradle distribution|"
    r"Could not find or load main class org\.gradle|"
    r"gradlew: (?:No such file|Permission denied|not found)|"
    r"Connection (?:refused|timed out|reset)|UnknownHostException|"
    r"Could not create service of type|Unable to start the daemon|"
    r"Plugin \[id: '[^']+'\] was not found|"
    r"A problem occurred configuring (?:root )?project",
    re.IGNORECASE,
)
_NO_TESTS = re.compile(r"No tests found for given includes")
_FAILURE_BLOCK_END = re.compile(r"^\S")


def _simple_class(name: str) -> str:
    return name.rsplit(".", 1)[-1]


def _strip_params(name: str) -> str:
    """`method(String)[1]` -> `method`; display names stay intact."""
    return re.sub(r"\(.*$", "", name).strip()


def _failures(output: str) -> list[tuple[str, str]]:
    """(test id, headline message) of every reported test failure."""
    lines = output.splitlines()
    found: list[tuple[str, str]] = []
    for index, line in enumerate(lines):
        match = _TEST_LINE.match(line)
        if match is None or match["status"] != "FAILED":
            continue
        test_id = _test_id(match)
        headline = ""
        for follower in lines[index + 1 :]:
            if follower.strip() and not _FAILURE_BLOCK_END.match(follower):
                headline = follower.strip()
                break
            if follower.strip():
                break
        found.append((test_id, headline))
    return found


def _test_id(match: re.Match[str]) -> str:
    return f"{_simple_class(match['cls'])} > {_strip_params(match['name'])}"


def _classify_message(message: str) -> TestOutcome:
    if "NotImplementedError" in message:
        return TestOutcome.NOT_IMPLEMENTED
    if any(
        token in message
        for token in (
            "AssertionError",
            "AssertionFailedError",
            "ComparisonFailure",
            "ComparisonFailed",
            "MultipleFailuresError",
        )
    ):
        return TestOutcome.ASSERTION_FAILURE
    return TestOutcome.RUNTIME_ERROR


def _aggregate(outcomes: list[TestOutcome]) -> TestOutcome:
    for candidate in (
        TestOutcome.RUNTIME_ERROR,
        TestOutcome.ASSERTION_FAILURE,
        TestOutcome.NOT_IMPLEMENTED,
    ):
        if candidate in outcomes:
            return candidate
    return TestOutcome.RUNTIME_ERROR


def _ran_tests(output: str) -> bool:
    """Whether any test task actually executed (or was verified up to date)."""
    ran: list[str] = []
    for line in output.splitlines():
        match = _TASK_LINE.match(line.strip())
        if match is None:
            continue
        task = match["path"].rsplit(":", 1)[-1]
        if match["status"] in ("NO-SOURCE", "SKIPPED"):
            continue
        if task == "test" or re.fullmatch(r"test\w*UnitTest|\w*Test", task):
            ran.append(task)
    # `test` is a lifecycle task in Android modules and prints even when the
    # variant tasks it depends on had no sources.
    real = [task for task in ran if task != "test"]
    return bool(real) or ("test" in ran and not _has_android_tasks(output))


def _has_android_tasks(output: str) -> bool:
    return bool(re.search(r"^> Task \S*:test\w+UnitTest", output, re.MULTILINE))


class KotlinTestProfile(TestProfile):
    keep = re.compile(
        r"^(?:\S[^\n]* > .+ FAILED$|\s+\S*(?:Error|Exception|Failure)\S*"
        r"|\s+at \S+\.kt:\d+|\s+Caused by:|e: |error: |> Task .* FAILED|"
        r"FAILURE:|\* What went wrong:|Execution failed|BUILD FAILED|"
        r"\d+ tests? completed|No tests found|.*\.kt:\d+)"
    )
    noise = re.compile(
        r"org\.gradle\.|org\.junit\.|jdk\.internal|java\.base/|"
        r"sun\.reflect|/\.gradle/|worker\.org\.gradle|" + _DAEMON_RETRY.pattern
    )

    def failed_test_ids(self, output: str) -> frozenset[str]:
        return frozenset(test_id for test_id, _ in _failures(output))

    def failed_before_tests(self, exit_code: int, output: str) -> bool:
        return (
            exit_code != 0
            and bool(_FAILED_COMPILE_TASK.search(output))
            and not _ran_tests(output)
            and not self.failed_test_ids(output)
        )

    def observed_tests(self, output: str) -> ObservedTests:
        observed = ObservedTests()
        for line in output.splitlines():
            if match := _TEST_LINE.fullmatch(line):
                ids = (
                    observed.passed
                    if match["status"] == "PASSED"
                    else observed.failed
                )
                ids.add(_test_id(match))
        return observed

    def classify(self, exit_code: int, output: str) -> TestOutcome:
        if exit_code == 0:
            return (
                TestOutcome.PASSED
                if _ran_tests(output)
                else TestOutcome.NO_TESTS
            )
        if _NO_TESTS.search(output):
            return TestOutcome.NO_TESTS
        failures = _failures(output)
        # Test failures are reported by tasks that compiled fine, and the
        # infrastructure patterns would also match a failing test's own text.
        if not failures:
            if _INFRA.search(output):
                return TestOutcome.INFRA_ERROR
            if _COMPILE.search(output):
                return TestOutcome.COMPILATION_ERROR
            return TestOutcome.RUNTIME_ERROR
        if _COMPILE.search(output):
            return TestOutcome.COMPILATION_ERROR
        return _aggregate([_classify_message(msg) for _, msg in failures])
