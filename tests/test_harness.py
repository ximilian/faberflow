from __future__ import annotations

import errno
import os
import shlex
import shutil
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from faberflow import harness
from faberflow.drivers import GoTestProfile, PythonTestProfile
from faberflow.harness import (
    TestRunner,
    build_command,
    evaluate_red,
    failure_signature,
    foreign_stubs,
    run_guarded,
)
from faberflow.state import TestOutcome, TestResult
from faberflow.traceback_filter import (
    estimate_tokens,
    filter_test_output,
    truncate_to_budget,
)
from tests.conftest import git

PY = PythonTestProfile()
GO = GoTestProfile()

PY_ASSERT = """F                                                                        [100%]
=================================== FAILURES ===================================
___________________________________ test_add ___________________________________

    def test_add():
>       assert add(2, 3) == 5
E       assert 0 == 5

tests/test_add.py:4: AssertionError
=========================== short test summary info ============================
FAILED tests/test_add.py::test_add - assert 0 == 5
1 failed in 0.01s
"""

PY_NOT_IMPL = "FAILED tests/test_add.py::test_add - NotImplementedError\n1 failed in 0.01s\n"
PY_NOT_IMPL_TRUNCATED = """FFFFFFFF                                                                 [100%]
=================================== FAILURES ===================================
_____________________ test_round_trip_preserves_field[0] _______________________

    def test_round_trip_preserves_field():
>       create_budget()
E       NotImplementedError: epic_budgets.create_budget is not implemented

tests/test_budget.py:10: NotImplementedError
=========================== short test summary info ============================
FAILED tests/test_budget.py::test_round_trip_preserves_field[0]
FAILED tests/test_budget.py::test_upsert_inserts_unseen_key - Not...
FAILED tests/test_budget.py::test_delete_removes_budget - NotImpl...
3 failed in 0.01s
"""
# Summary lines wider than the 80-column default carry no message, so the
# classifier falls back to `E` lines, which include assertion explanations.
PY_EXPLAINED_ASSERT = """=================================== FAILURES ===================================
_________________ test_errors_are_importable_from_the_package __________________
>           assert hasattr(tui_jira.store, name)
E           AssertionError: assert False
E            +  where False = hasattr(<module 'tui_jira.store'>, 'StoreError')
E            +    where <module 'tui_jira.store'> = tui_jira.store
tests/store/test_errors.py:53: AssertionError
____________ TestEnsureUtcDatetime.test_returns_utc_value_unchanged ____________
>       raise NotImplementedError
E       NotImplementedError
src/tui_jira/store/values.py:15: NotImplementedError
=========================== short test summary info ============================
FAILED tests/store/test_errors.py::test_errors_are_importable_from_the_package
FAILED tests/store/test_values.py::TestEnsureUtcDatetime::test_returns_utc_value_unchanged
"""
PY_EXPLAINED_CRASH = f"""{PY_EXPLAINED_ASSERT}
____________________________________ test_x ____________________________________
E       TypeError: unsupported operand
E         detail line
FAILED tests/test_x.py::test_x_with_a_very_long_name_that_drops_the_message
"""
PY_MIXED = (
    "FAILED t.py::a - assert 1 == 2\nFAILED t.py::b - TypeError: bad operand\n"
)
PY_COLLECT = "ERROR collecting tests/test_add.py\nE   ModuleNotFoundError: No module named 'calc.add'\n"
PY_NAME = "FAILED t.py::a - NameError: name 'add' is not defined\n"
# One missing import must not mask a run whose other failures are valid red.
PY_NAME_MIXED = (
    "FAILED t.py::a - NotImplementedError\n"
    "FAILED t.py::b - NotImplementedError\n"
    "FAILED t.py::c - NameError: name 'TrendPoint' is not defined\n"
)
PY_NO_PYTEST = "/usr/bin/python3: No module named pytest\n"
UV_FAILURE = "error: Failed to spawn: `python`\n  Caused by: No such file\n"


@pytest.mark.parametrize(
    ("code", "output", "expected"),
    [
        (0, "1 passed", TestOutcome.PASSED),
        (5, "no tests ran", TestOutcome.NO_TESTS),
        (1, PY_ASSERT, TestOutcome.ASSERTION_FAILURE),
        (1, PY_NOT_IMPL, TestOutcome.NOT_IMPLEMENTED),
        (1, PY_NOT_IMPL_TRUNCATED, TestOutcome.NOT_IMPLEMENTED),
        (1, PY_EXPLAINED_ASSERT, TestOutcome.ASSERTION_FAILURE),
        (1, PY_EXPLAINED_CRASH, TestOutcome.RUNTIME_ERROR),
        (1, PY_MIXED, TestOutcome.RUNTIME_ERROR),
        (2, PY_COLLECT, TestOutcome.COMPILATION_ERROR),
        (1, PY_COLLECT, TestOutcome.COMPILATION_ERROR),
        (1, PY_NAME, TestOutcome.UNDEFINED_NAME),
        (1, PY_NAME_MIXED, TestOutcome.UNDEFINED_NAME),
        (1, "E   assert False\n", TestOutcome.ASSERTION_FAILURE),
        (1, "weird crash", TestOutcome.RUNTIME_ERROR),
        (1, PY_NO_PYTEST, TestOutcome.INFRA_ERROR),
        (
            2,
            "python: can't open file 'x.py': [Errno 2]\n",
            TestOutcome.INFRA_ERROR,
        ),
        (2, UV_FAILURE, TestOutcome.INFRA_ERROR),
        (2, f"warning: stale lock\n{UV_FAILURE}", TestOutcome.INFRA_ERROR),
        (
            1,
            "FAILED t.py::a - AssertionError\nerror: Failed to connect\n",
            TestOutcome.ASSERTION_FAILURE,
        ),
        (
            1,
            "E   ModuleNotFoundError: No module named 'pytest_x'\n",
            TestOutcome.COMPILATION_ERROR,
        ),
    ],
)
def test_classify_python(code: int, output: str, expected: TestOutcome) -> None:
    assert PY.classify(code, output) is expected


GO_ASSERT = """--- FAIL: TestAdd (0.00s)
    add_test.go:8: Add(2, 3) = 0, want 5
FAIL
FAIL\texample.com/calc\t0.002s
"""
GO_BUILD = """# example.com/calc [example.com/calc.test]
./add_test.go:8:9: undefined: Add
FAIL\texample.com/calc [build failed]
"""
GO_PANIC_STUB = (
    "--- FAIL: TestAdd (0.00s)\npanic: not implemented [recovered]\n"
)
GO_PANIC = "--- FAIL: TestAdd (0.00s)\npanic: runtime error: index out of range [recovered]\n"


@pytest.mark.parametrize(
    ("code", "output", "expected"),
    [
        (0, "ok  \texample.com/calc\t0.01s\n", TestOutcome.PASSED),
        (0, "?   \texample.com/calc\t[no test files]\n", TestOutcome.NO_TESTS),
        (1, GO_ASSERT, TestOutcome.ASSERTION_FAILURE),
        (1, GO_BUILD, TestOutcome.COMPILATION_ERROR),
        (2, GO_PANIC_STUB, TestOutcome.NOT_IMPLEMENTED),
        (2, GO_PANIC, TestOutcome.RUNTIME_ERROR),
    ],
)
def test_classify_go(code: int, output: str, expected: TestOutcome) -> None:
    assert GO.classify(code, output) is expected


@pytest.mark.parametrize(
    ("outcome", "accepted"),
    [
        (TestOutcome.PASSED, False),
        (TestOutcome.COMPILATION_ERROR, False),
        (TestOutcome.UNDEFINED_NAME, False),
        (TestOutcome.RUNTIME_ERROR, False),
        (TestOutcome.NO_TESTS, False),
        (TestOutcome.TIMEOUT, False),
        (TestOutcome.OUTPUT_LIMIT, False),
        (TestOutcome.INFRA_ERROR, False),
        (TestOutcome.ASSERTION_FAILURE, True),
        (TestOutcome.NOT_IMPLEMENTED, True),
    ],
)
def test_red_protocol(outcome: TestOutcome, accepted: bool) -> None:
    result = TestResult(
        command=["x"],
        exit_code=0 if outcome is TestOutcome.PASSED else 1,
        outcome=outcome,
        output="",
    )
    assert evaluate_red(result).accepted is accepted


def test_undefined_name_verdict_names_the_symbol_and_location() -> None:
    """The rejection must say which name is missing, not just "no compile"."""
    output = (
        "FAILED tests/test_trends.py::TestSignature::test_annotations\n"
        "tests/test_trends.py:551: NameError\n"
        "E       NameError: name 'TrendPoint' is not defined\n"
    )
    result = _result(output, TestOutcome.UNDEFINED_NAME)

    verdict = evaluate_red(result)

    assert verdict.accepted is False
    assert "TrendPoint" in verdict.reason
    assert "tests/test_trends.py:551" in verdict.reason
    assert "import" in verdict.reason


def test_undefined_name_verdict_without_location_names_the_symbol() -> None:
    result = _result(PY_NAME, TestOutcome.UNDEFINED_NAME)

    verdict = evaluate_red(result)

    assert verdict.accepted is False
    assert "'add'" in verdict.reason


def test_build_command_expands_targets_without_shell() -> None:
    assert build_command("pytest -q {targets}", ["a b.py", "c.py"]) == [
        "pytest",
        "-q",
        "a b.py",
        "c.py",
    ]
    assert build_command("go test {targets}", []) == ["go", "test"]
    assert build_command("make test", ["ignored"]) == ["make", "test"]


def test_runner_executes_real_pytest(tmp_path: Path) -> None:
    (tmp_path / "test_x.py").write_text("def test_x():\n    assert 1 == 2\n")
    runner = TestRunner(
        PY,
        f"{sys.executable} -m pytest -q -p no:cacheprovider {{targets}}",
        120,
        1500,
    )
    result = runner.run(tmp_path, ["test_x.py"])
    assert result.outcome is TestOutcome.ASSERTION_FAILURE
    assert "assert 1 == 2" in result.output
    assert str(tmp_path) not in result.output


def test_runner_timeout_and_missing_binary(tmp_path: Path) -> None:
    slow = TestRunner(
        PY, f"{sys.executable} -c 'import time; time.sleep(5)'", 1, 1500
    )
    assert slow.run(tmp_path, []).outcome is TestOutcome.TIMEOUT
    missing = TestRunner(PY, "definitely-not-a-binary-xyz", 5, 1500)
    result = missing.run(tmp_path, [])
    assert result.exit_code == 127
    assert result.outcome is TestOutcome.INFRA_ERROR


def test_runner_does_not_leak_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-secret")
    monkeypatch.setenv("PROJECT_FLAG", "forwarded")
    script = (
        "import os; print(os.environ.get('OPENAI_API_KEY', 'absent'), "
        "os.environ.get('PROJECT_FLAG', 'absent'))"
    )
    runner = TestRunner(
        PY,
        f"{sys.executable} -c {shlex.quote(script)}",
        30,
        1500,
        pass_env=("PROJECT_FLAG",),
    )
    output = runner.run(tmp_path, []).output
    assert "synthetic-secret" not in output
    assert "absent forwarded" in output


def test_runner_output_limit_is_a_failure(tmp_path: Path) -> None:
    script = "import sys\nwhile True: sys.stdout.write('x' * 65536)"
    runner = TestRunner(
        PY,
        f"{sys.executable} -c {shlex.quote(script)}",
        30,
        1500,
        max_output_bytes=100_000,
    )
    result = runner.run(tmp_path, [])
    assert result.outcome is TestOutcome.OUTPUT_LIMIT
    assert not result.passed and result.duration_seconds < 20


@pytest.mark.parametrize(
    ("error", "exit_code"),
    [
        (errno.ENOENT, 127),
        (errno.EACCES, 126),
        (errno.ENOEXEC, 126),
        (errno.ENOTDIR, 126),
        (errno.EAGAIN, 126),
        (errno.EMFILE, 126),
        (errno.ENOMEM, 126),
    ],
)
def test_runner_reports_launch_failures_as_infra(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    error: int,
    exit_code: int,
) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise OSError(error, os.strerror(error))

    monkeypatch.setattr(harness, "run_bounded", fail)
    result = TestRunner(PY, "pytest -q", 5, 1500).run(tmp_path, [])
    assert result.outcome is TestOutcome.INFRA_ERROR
    assert result.exit_code == exit_code
    assert errno.errorcode[error] in result.output


def test_runner_real_launch_failures_are_infra(tmp_path: Path) -> None:
    script = tmp_path / "no-shebang"
    script.write_text("echo hi\n")
    script.chmod(0o755)
    bad_format = TestRunner(PY, shlex.quote(str(script)), 5, 1500)
    result = bad_format.run(tmp_path, [])
    assert result.outcome is TestOutcome.INFRA_ERROR
    assert "ENOEXEC" in result.output
    runner = TestRunner(PY, f"{shlex.quote(sys.executable)} -c pass", 5, 1500)
    missing_cwd = runner.run(tmp_path / "gone", [])
    assert missing_cwd.outcome is TestOutcome.INFRA_ERROR


def test_runner_does_not_hide_programming_errors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def bug(*args: object, **kwargs: object) -> None:
        raise RuntimeError("bug")

    monkeypatch.setattr(harness, "run_bounded", bug)
    with pytest.raises(RuntimeError, match="bug"):
        TestRunner(PY, "pytest", 5, 1500).run(tmp_path, [])


@pytest.mark.parametrize(
    "template", ["", "   ", "{targets}", "{targets} -q", "pytest 'open"]
)
def test_command_template_must_start_with_an_executable(template: str) -> None:
    with pytest.raises(ValueError):
        build_command(template, ["t.py"])


PASSED = TestResult(
    command=["fake"], exit_code=0, outcome=TestOutcome.PASSED, output=""
)


class MutatingSuite:
    def __init__(self, mutate: Callable[[Path], object]) -> None:
        self.mutate = mutate
        self.calls = 0

    def run(self, cwd: Path, targets: list[str]) -> TestResult:
        self.calls += 1
        self.mutate(cwd)
        return PASSED


@pytest.fixture
def candidate(git_repo: Path) -> Path:
    """A worktree with dirty, untracked, symlinked and ignored paths."""
    (git_repo / ".gitignore").write_text("*.log\n")
    git(git_repo, "add", ".gitignore")
    git(git_repo, "commit", "-q", "-m", "ignore logs")
    (git_repo / "calc" / "registry.py").write_text("dirty = 1\n")
    (git_repo / "calc" / "new.py").write_text("new = 1\n")
    (git_repo / "link").symlink_to("calc/__init__.py")
    return git_repo


def _rename(root: Path) -> None:
    (root / "calc" / "__init__.py").rename(root / "calc" / "init.py")


def _retarget(root: Path) -> None:
    (root / "link").unlink()
    (root / "link").symlink_to("calc/registry.py")


MUTATIONS: dict[str, tuple[Callable[[Path], object], set[str]]] = {
    "tracked": (
        lambda r: (r / "calc/__init__.py").write_text("x = 2\n"),
        {"calc/__init__.py"},
    ),
    "already dirty": (
        lambda r: (r / "calc/registry.py").write_text("dirty = 2\n"),
        {"calc/registry.py"},
    ),
    "untracked": (
        lambda r: (r / "calc/new.py").write_text("new = 2\n"),
        {"calc/new.py"},
    ),
    "created": (
        lambda r: (r / "calc/extra.py").write_text(""),
        {"calc/extra.py"},
    ),
    "deleted": (
        lambda r: (r / "calc/__init__.py").unlink(),
        {"calc/__init__.py"},
    ),
    "renamed": (_rename, {"calc/__init__.py", "calc/init.py"}),
    "mode": (
        lambda r: (r / "calc/__init__.py").chmod(0o755),
        {"calc/__init__.py"},
    ),
    "symlink": (_retarget, {"link"}),
    "staged": (
        lambda r: git(r, "add", "calc/registry.py"),
        {"calc/registry.py"},
    ),
}


@pytest.mark.parametrize("name", sorted(MUTATIONS))
def test_guarded_run_detects_persistent_changes(
    candidate: Path, name: str
) -> None:
    mutate, expected = MUTATIONS[name]
    guarded = run_guarded(MutatingSuite(mutate), candidate, [])
    assert guarded.result.passed
    assert guarded.changes and set(guarded.changes.paths) == expected
    assert not guarded.changes.head_moved


def test_guarded_run_detects_commits(candidate: Path) -> None:
    suite = MutatingSuite(lambda r: git(r, "commit", "-qam", "sneaky"))
    guarded = run_guarded(suite, candidate, [])
    assert guarded.changes.head_moved


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: None,
        lambda r: (r / "run.log").write_text("artifact"),
        lambda r: (r / "calc" / "debug.log").write_text("artifact"),
    ],
    ids=["read-only", "ignored", "nested-ignored"],
)
def test_guarded_run_allows_ignored_artifacts(
    candidate: Path, mutate: Callable[[Path], object]
) -> None:
    guarded = run_guarded(MutatingSuite(mutate), candidate, [])
    assert guarded.result.passed and not guarded.changes


def test_guarded_run_needs_an_inspectable_worktree(tmp_path: Path) -> None:
    suite = MutatingSuite(lambda r: None)
    guarded = run_guarded(suite, tmp_path / "gone", [])
    assert guarded.result.outcome is TestOutcome.INFRA_ERROR
    assert suite.calls == 0


def test_guarded_run_fails_closed_when_tests_destroy_the_worktree(
    candidate: Path,
) -> None:
    guarded = run_guarded(MutatingSuite(shutil.rmtree), candidate, [])
    assert guarded.result.outcome is TestOutcome.INFRA_ERROR
    assert not guarded.result.passed


def test_traceback_filter_strips_library_frames() -> None:
    raw = (
        "Traceback (most recent call last):\n"
        '  File "/usr/lib/python3.12/site-packages/pluggy/_hooks.py", line 1, in call\n'
        "    noise()\n"
        '  File "/work/tree/calc/add.py", line 3, in add\n'
        "    raise NotImplementedError\n"
        "NotImplementedError\n"
        "FAILED tests/test_add.py::test_add - NotImplementedError\n"
    )
    out = filter_test_output(raw, PY, Path("/work/tree"))
    assert "site-packages" not in out and "noise()" not in out
    assert 'File "calc/add.py", line 3' in out
    assert "raise NotImplementedError" in out
    assert "FAILED tests/test_add.py::test_add" in out


def test_go_filter_strips_runtime_frames() -> None:
    raw = (
        GO_ASSERT
        + "\t/usr/local/go/src/testing/testing.go:1595 +0x10\nunrelated line\n"
    )
    out = filter_test_output(raw, GO)
    assert (
        "add_test.go:8" in out
        and "/usr/local/go" not in out
        and "unrelated" not in out
    )


def test_budget_is_enforced() -> None:
    raw = "\n".join(f"E   assert {i} == {i + 1}" for i in range(5000))
    out = filter_test_output(raw, PY, budget_tokens=1500)
    assert estimate_tokens(out) <= 1500
    assert "truncated" in out
    assert out.startswith("E   assert 0 == 1")
    assert out.rstrip().endswith("E   assert 4999 == 5000")
    assert truncate_to_budget("short", 10) == "short"


def _result(output: str, outcome: TestOutcome) -> TestResult:
    return TestResult(
        command=["pytest"], exit_code=1, outcome=outcome, output=output
    )


def test_failure_signature_is_stable_for_the_same_failure() -> None:
    first = _result(PY_ASSERT, TestOutcome.ASSERTION_FAILURE)
    # Same failing test and assertion, different incidental output.
    second = _result(
        PY_ASSERT.replace("F     ", "F  ").replace("[100%]", "[ 50%]"),
        TestOutcome.ASSERTION_FAILURE,
    )
    assert failure_signature(first, PY) == failure_signature(second, PY)


def test_failure_signature_changes_with_the_failing_test() -> None:
    first = _result(PY_ASSERT, TestOutcome.ASSERTION_FAILURE)
    other = _result(
        PY_ASSERT.replace("test_add", "test_mul"),
        TestOutcome.ASSERTION_FAILURE,
    )
    assert failure_signature(first, PY) != failure_signature(other, PY)


def test_failure_signature_changes_with_the_assertion() -> None:
    first = _result(PY_ASSERT, TestOutcome.ASSERTION_FAILURE)
    other = _result(
        PY_ASSERT.replace("assert 0 == 5", "assert 1 == 5"),
        TestOutcome.ASSERTION_FAILURE,
    )
    assert failure_signature(first, PY) != failure_signature(other, PY)


def test_failure_signature_is_empty_for_a_pass() -> None:
    assert failure_signature(_result("", TestOutcome.PASSED), PY) == ""


def test_python_profile_reads_failed_test_ids_from_truncated_summaries() -> (
    None
):
    # `-q` truncates the message, never the id; collection errors are ids too.
    assert PY.failed_test_ids(PY_NOT_IMPL_TRUNCATED) == frozenset(
        {
            "tests/test_budget.py::test_round_trip_preserves_field[0]",
            "tests/test_budget.py::test_upsert_inserts_unseen_key",
            "tests/test_budget.py::test_delete_removes_budget",
        }
    )
    assert PY.failed_test_ids("") == frozenset()


def test_go_profile_reads_failed_test_ids_including_subtests() -> None:
    output = (
        "--- FAIL: TestAdd (0.00s)\n"
        "    --- FAIL: TestAdd/negative (0.00s)\n"
        "--- PASS: TestMul (0.00s)\n"
        "--- FAIL: TestDiv (0.00s)\n"
    )
    assert GO.failed_test_ids(output) == frozenset(
        {"TestAdd", "TestAdd/negative", "TestDiv"}
    )


# Shape of a facade test reaching a sibling task's stub (tui-jira log).
PY_FOREIGN_STUB = """F                                                                        [100%]
=================================== FAILURES ===================================
_____________ test_default_date_window_is_reachable_and_documented _____________
>       window = namespace["default_date_window"](CLOCK)
tests/test_ui_history_public_api.py:197: 
>       raise NotImplementedError
E       NotImplementedError
src/pkg/history_data.py:68: NotImplementedError
___________________________________ test_add ___________________________________
>       raise NotImplementedError
E       NotImplementedError
src/pkg/__init__.py:3: NotImplementedError
=========================== short test summary info ============================
FAILED tests/test_ui_history_public_api.py::test_default_date_window_is_reachable_and_documented
FAILED tests/test_ui_history_public_api.py::test_add
2 failed in 0.01s
"""


def test_python_profile_reads_the_sources_of_reached_stubs() -> None:
    assert PY.not_implemented_sources(PY_FOREIGN_STUB) == frozenset(
        {"src/pkg/history_data.py", "src/pkg/__init__.py"}
    )
    assert PY.not_implemented_sources(PY_ASSERT) == frozenset()
    assert GO.not_implemented_sources(PY_FOREIGN_STUB) == frozenset()


def test_foreign_stubs_names_only_unowned_contract_modules() -> None:
    result = _result(PY_FOREIGN_STUB, TestOutcome.NOT_IMPLEMENTED)
    contracts = ["src/pkg/history_data.py", "src/pkg/__init__.py"]
    assert foreign_stubs(result, PY, ["src/pkg/__init__.py"], contracts) == [
        "src/pkg/history_data.py"
    ]
    # A stub outside the plan's contracts is not another task's work.
    assert foreign_stubs(result, PY, ["src/pkg/__init__.py"], []) == []
    assert foreign_stubs(result, PY, contracts, contracts) == []
