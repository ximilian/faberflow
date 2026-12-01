from __future__ import annotations

from faberflow.config import default_config
from faberflow.drivers import KotlinDriver
from faberflow.drivers.test_profiles import KotlinTestProfile
from faberflow.state import TestOutcome
from faberflow.traceback_filter import filter_test_output

PROFILE = KotlinTestProfile()

PASSED = """\
> Task :compileKotlin UP-TO-DATE
> Task :test

BUILD SUCCESSFUL in 4s
"""

ANDROID_NO_TESTS = """\
> Task :app:testDebugUnitTest NO-SOURCE
> Task :app:test

BUILD SUCCESSFUL in 2s
"""

ANDROID_PASSED = """\
> Task :app:testDebugUnitTest
> Task :app:test

BUILD SUCCESSFUL in 20s
"""

ASSERTION = """\
> Task :test FAILED

com.x.CounterTest > T1-adds one() FAILED
    org.opentest4j.AssertionFailedError at CounterTest.kt:14

2 tests completed, 1 failed

FAILURE: Build failed with an exception.
"""

NOT_IMPLEMENTED = """\
> Task :test FAILED

com.x.CounterTest > inc() FAILED
    kotlin.NotImplementedError: An operation is not implemented. at Counter.kt:6

FAILURE: Build failed with an exception.
"""

COMPILE = """\
> Task :compileTestKotlin FAILED
e: file:///w/src/test/kotlin/CounterTest.kt:5:9 Unresolved reference 'inc'.

FAILURE: Build failed with an exception.
* What went wrong:
Execution failed for task ':compileTestKotlin'.
> Compilation error. See log for more details
"""


def test_pass_and_no_tests() -> None:
    assert PROFILE.classify(0, PASSED) is TestOutcome.PASSED
    assert PROFILE.classify(0, ANDROID_PASSED) is TestOutcome.PASSED
    assert PROFILE.classify(0, ANDROID_NO_TESTS) is TestOutcome.NO_TESTS
    assert (
        PROFILE.classify(0, "> Task :test NO-SOURCE\n") is TestOutcome.NO_TESTS
    )
    assert (
        PROFILE.classify(1, "No tests found for given includes: [*A.b]")
        is TestOutcome.NO_TESTS
    )


def test_failures_are_classified() -> None:
    assert PROFILE.classify(1, ASSERTION) is TestOutcome.ASSERTION_FAILURE
    assert PROFILE.classify(1, NOT_IMPLEMENTED) is TestOutcome.NOT_IMPLEMENTED
    assert PROFILE.classify(1, COMPILE) is TestOutcome.COMPILATION_ERROR
    mixed = ASSERTION + NOT_IMPLEMENTED.replace("> Task :test FAILED", "")
    assert PROFILE.classify(1, mixed) is TestOutcome.ASSERTION_FAILURE


def test_infrastructure_failures() -> None:
    sdk = "* What went wrong:\nSDK location not found. Define a valid SDK\n"
    assert PROFILE.classify(1, sdk) is TestOutcome.INFRA_ERROR
    offline = "Could not resolve org.junit:junit-bom:5.10\n"
    assert PROFILE.classify(1, offline) is TestOutcome.INFRA_ERROR
    assert PROFILE.classify(1, "boom") is TestOutcome.RUNTIME_ERROR


DAEMON_RETRY = """\
e: The daemon has terminated unexpectedly on startup attempt #1 with error code: 0. The daemon process output:
    1. Kotlin compile daemon is ready
"""


def test_kotlin_daemon_retry_notice_is_not_an_infra_error() -> None:
    # The notice precedes real compile errors and also appears on green builds.
    compile_error = COMPILE.replace("e: file:", DAEMON_RETRY + "e: file:", 1)
    assert PROFILE.classify(1, compile_error) is TestOutcome.COMPILATION_ERROR
    assert PROFILE.classify(0, PASSED + DAEMON_RETRY) is TestOutcome.PASSED
    # Real test failures keep their own classification.
    assert (
        PROFILE.classify(1, DAEMON_RETRY + ASSERTION)
        is TestOutcome.ASSERTION_FAILURE
    )
    # Genuine environment failures next to the notice are still infra.
    dependency = DAEMON_RETRY + "Could not resolve org.junit:junit-bom:5.10\n"
    assert PROFILE.classify(1, dependency) is TestOutcome.INFRA_ERROR


def test_kotlin_daemon_retry_notice_is_hidden_from_the_builder() -> None:
    compile_error = COMPILE.replace("e: file:", DAEMON_RETRY + "e: file:", 1)
    shown = filter_test_output(compile_error, PROFILE)
    assert "daemon has terminated" not in shown
    assert "Unresolved reference 'inc'" in shown


def test_setup_requires_a_failed_compile_task_before_any_test_task() -> None:
    assert PROFILE.failed_before_tests(1, COMPILE)
    assert not PROFILE.failed_before_tests(1, "> Task :core:test\n" + COMPILE)
    assert not PROFILE.failed_before_tests(1, ASSERTION)
    assert not PROFILE.failed_before_tests(
        1, "1 test failed: Unresolved reference"
    )


def test_failed_test_ids_are_stable() -> None:
    assert PROFILE.failed_test_ids(ASSERTION) == {"CounterTest > T1-adds one"}
    nested = "com.x.A$Inner > works(String)[1] FAILED\n    java.lang.Boom\n"
    assert PROFILE.failed_test_ids(nested) == {"A$Inner > works"}
    assert PROFILE.failed_test_ids(PASSED) == frozenset()


def test_gradle_control_distinguishes_named_passes_from_task_success() -> None:
    observed = PROFILE.observed_tests(
        "com.demo.A$Inner > works(String)[1] PASSED\n"
        "com.demo.A$Inner > broken() FAILED\n"
        "com.demo.A$Inner > disabled() SKIPPED\n" + PASSED
    )
    assert observed.passed == {"A$Inner > works"}
    assert observed.failed == {"A$Inner > broken"}


def test_kotlin_defaults_in_new_projects() -> None:
    config = default_config("kotlin", "demo")
    assert config.language.test_command.startswith("./gradlew ")
    assert config.language.test_timeout_seconds == 1800
    assert "openjdk-17-jdk-headless" in config.sandbox.apt_packages
    assert "git" in config.sandbox.apt_packages
    assert default_config("python", "demo").language.test_timeout_seconds == 600
    assert "build/" in KotlinDriver.gitignore_entries
