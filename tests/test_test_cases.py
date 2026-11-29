from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from faberflow.drivers import GoDriver, PythonDriver
from faberflow.policy import case_plan_errors
from faberflow.state import ArchitecturePlan, TestCase, TestPlan
from faberflow.test_cases import (
    amendment_controls,
    changed_cases,
    coverage_errors,
    scope_errors,
    untagged_tests,
)
from tests.conftest import add_task, plan_for

PY_TESTS = """\
import pytest


@pytest.mark.case("T1-sum")
def test_sum():
    assert 1 + 2 == 3


@pytest.mark.parametrize(
    "x", [pytest.param(1, marks=pytest.mark.case("T2-one"))]
)
def test_param(x):
    assert x == 1


@pytest.mark.case("T3-class")
class TestGroup:
    def test_inside(self):
        assert True is not False


def test_helper_check():
    assert 2 > 1
"""


def _case(case_id: str, criterion: str = "AC1", **extra: str) -> TestCase:
    return TestCase(
        case_id=case_id,
        criterion=criterion,
        given="g",
        when="w",
        then="t",
        **extra,
    )


@pytest.fixture
def py() -> PythonDriver:
    return PythonDriver()


def test_python_case_tags_cover_markers_params_and_classes(
    py: PythonDriver,
) -> None:
    assert py.test_case_ids(PY_TESTS, "tests/test_x.py") == {
        "T1-sum": ["test_sum"],
        "T2-one": ["test_param"],
        "T3-class": ["TestGroup.test_inside"],
    }
    assert untagged_tests(py, {"tests/test_x.py": PY_TESTS}) == [
        "tests/test_x.py::test_helper_check"
    ]


def test_coverage_reports_missing_and_unknown_cases(py: PythonDriver) -> None:
    plan = TestPlan(
        task_id="t1",
        cases=[_case("T1-sum"), _case("T2-one"), _case("T4-missing")],
    )
    errors = coverage_errors(py, {"tests/test_x.py": PY_TESTS}, plan)
    assert len(errors) == 2
    assert "T4-missing" in errors[0]
    assert "T3-class (tests/test_x.py::TestGroup.test_inside)" in errors[1]


def test_scope_allows_only_the_named_case(py: PythonDriver) -> None:
    edited = PY_TESTS.replace("1 + 2 == 3", "1 + 2 == 4")
    assert changed_cases(py, PY_TESTS, edited, "t.py") == {"T1-sum"}
    assert scope_errors(py, PY_TESTS, edited, "t.py", {"T1-sum"}) == []
    assert scope_errors(py, PY_TESTS, edited, "t.py", {"T2-one"}) == [
        "t.py: test_sum changed but is not tagged with T2-one"
    ]
    # An untagged test changed: no case can authorize it.
    helper = PY_TESTS.replace("2 > 1", "3 > 1")
    assert scope_errors(py, PY_TESTS, helper, "t.py", {"T1-sum"})


def test_scope_rejects_deleted_tests_and_dropped_tags(py: PythonDriver) -> None:
    dropped = PY_TESTS.replace('@pytest.mark.case("T1-sum")\n', "")
    assert any(
        "dropped case tag(s) T1-sum" in e
        for e in scope_errors(py, PY_TESTS, dropped, "t.py", {"T1-sum"})
    )
    deleted = PY_TESTS.replace("def test_helper_check", "def helper_check")
    assert any(
        "removed test test_helper_check" in e
        for e in scope_errors(py, PY_TESTS, deleted, "t.py", {"T1-sum"})
    )


def test_case_marker_setup_skips_projects_that_register_it(
    py: PythonDriver, tmp_path: Path
) -> None:
    assert "conftest.py" in py.case_marker_setup(tmp_path)
    (tmp_path / "pyproject.toml").write_text(
        '[tool.pytest.ini_options]\nmarkers = ["case(id): planned case"]\n'
    )
    assert py.case_marker_setup(tmp_path) == {}


@pytest.mark.parametrize(
    "hook",
    [
        "def pytest_configure(config): config.original_ran = True\n",
        "from shared_hooks import pytest_configure\n",
    ],
)
def test_case_marker_setup_preserves_an_existing_configure_hook(
    py: PythonDriver, tmp_path: Path, hook: str
) -> None:
    (tmp_path / "shared_hooks.py").write_text(
        "def pytest_configure(config): config.original_ran = True\n"
    )
    (tmp_path / "conftest.py").write_text(hook)
    updated = py.case_marker_setup(tmp_path)["conftest.py"]
    (tmp_path / "conftest.py").write_text(updated)
    assert py.case_marker_setup(tmp_path) == {}
    (tmp_path / "test_hook.py").write_text(
        'import pytest\n@pytest.mark.case("T1-hook")\ndef test_hook(pytestconfig): assert pytestconfig.original_ran\n'
    )
    subprocess.run(
        [sys.executable, "-m", "pytest", "--strict-markers", "-q"],
        cwd=tmp_path,
        check=True,
    )


def test_coverage_is_relative_to_the_task_baseline(py: PythonDriver) -> None:
    plan = TestPlan(task_id="next", cases=[_case("T1-sum")])
    baseline = {"test_calc.py": PY_TESTS}
    assert coverage_errors(py, baseline, plan, baseline) == [
        "no test is tagged with planned case(s) T1-sum; tag each test with the case it implements"
    ]
    new = (
        PY_TESTS
        + '\n@pytest.mark.case("T1-sum")\ndef test_new_sum():\n    assert sum([2, 4]) == 6\n'
    )
    assert not coverage_errors(py, {"test_calc.py": new}, plan, baseline)


@pytest.mark.go
def test_go_case_tags_are_subtest_and_table_names() -> None:
    source = (
        "package calc\n\n"
        'import "testing"\n\n'
        "func TestAdd(t *testing.T) {\n"
        '\tt.Run("T1-sum", func(t *testing.T) {})\n'
        '\tcases := []struct{ name string }{{name: "T2-zero"}}\n'
        "\t_ = cases\n"
        "}\n\n"
        "func TestPlain(t *testing.T) {}\n"
    )
    go = GoDriver()
    assert go.test_case_ids(source, "calc/add_test.go") == {
        "T1-sum": ["TestAdd"],
        "T2-zero": ["TestAdd"],
    }
    assert untagged_tests(go, {"calc/add_test.go": source}) == [
        "calc/add_test.go::TestPlain"
    ]


def test_shared_fixture_change_is_not_an_isolated_case(
    py: PythonDriver,
) -> None:
    plan = TestPlan(task_id="calc", cases=[_case("T1-sum")])
    before = "EXPECTED = 5\n" + PY_TESTS
    human, controls = amendment_controls(
        py,
        before,
        before.replace("EXPECTED = 5", "EXPECTED = 6"),
        "t.py",
        plan,
        {"T1-sum"},
    )
    assert human and not controls


def test_new_tag_cannot_authorize_an_existing_test(py: PythonDriver) -> None:
    both = PY_TESTS.replace(
        "def test_helper_check",
        '@pytest.mark.case("T1-sum")\ndef test_helper_check',
    )
    assert scope_errors(py, PY_TESTS, both, "t.py", {"T1-sum"})


@pytest.mark.go
def test_go_table_needs_human_and_comments_do_not_count():
    driver = GoDriver()
    src = """package calc
import "testing"
func TestCalc(t *testing.T) {
    // t.Run("T3-comment", nil)
    for _, row := range []struct{name string; want int}{
        {name:"T1-first", want:1}, {name:"T2-next", want:2},
    } { t.Run(row.name, func(t *testing.T){
        if calc() != row.want { t.Fatal("wrong") }
    }) }
}
"""
    plan = TestPlan(task_id="calc", cases=[_case("T1-first"), _case("T2-next")])
    assert driver.test_case_ids(src, "calc_test.go").keys() == plan.case_ids
    human, controls = amendment_controls(
        driver,
        src,
        src.replace("want:2", "want:3"),
        "calc_test.go",
        plan,
        {"T1-first"},
    )
    assert human and not controls


def _plan() -> ArchitecturePlan:
    task = add_task("t-add", "add").model_copy(
        update={"acceptance_criteria": ["adds", "rejects floats"]}
    )
    return ArchitecturePlan(overview="Add the add operation.", tasks=[task])


def test_test_plan_errors_require_every_criterion_covered() -> None:
    plan = _plan()
    covered = TestPlan(
        task_id="t-add", cases=[_case("T1-add"), _case("T2-float", "AC2")]
    )
    assert case_plan_errors(plan, [covered]) == []
    partial = TestPlan(task_id="t-add", cases=[_case("T1-add")])
    assert case_plan_errors(plan, [partial]) == [
        "t-add: criterion AC2 has no test case"
    ]
    assert case_plan_errors(plan, []) == ["t-add: no test plan"]


def test_test_plan_errors_reject_unknown_refs_tasks_and_placeholders() -> None:
    plan = _plan()
    bad = TestPlan(
        task_id="t-add",
        cases=[
            _case("T1-add"),
            _case("T2-float", "AC2"),
            _case("T3-extra", "AC9"),
            TestCase(
                case_id="T4-todo",
                criterion="AC1",
                given="TODO",
                when="w",
                then="t",
            ),
        ],
    )
    stray = plan_for(add_task("t-gone", "add"))
    errors = case_plan_errors(plan, [bad, stray])
    assert "t-gone: test plan for an unknown task" in errors
    assert any("unknown criterion AC9" in e for e in errors)
    assert "t-add: T4-todo.given is a placeholder" in errors


@pytest.mark.parametrize("case_id", ["1-add", "T1", "T1-Add", "T1-a_b"])
def test_case_ids_follow_the_tag_convention(case_id: str) -> None:
    with pytest.raises(ValueError):
        _case(case_id)


def test_test_plan_rejects_duplicate_case_ids() -> None:
    with pytest.raises(ValueError, match="duplicate case ids"):
        TestPlan(task_id="t", cases=[_case("T1-a"), _case("T1-a")])
