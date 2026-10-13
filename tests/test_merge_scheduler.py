from __future__ import annotations

import pytest

from faberflow.drivers import PythonDriver, Unit
from faberflow.merge import merge_units, structural_merge
from faberflow.scheduler import (
    ModuleLockError,
    assert_no_module_overlap,
    overlapping_paths,
    select_wave,
)
from faberflow.state import TaskRecord, TaskStatus, TechnicalTask


def u(key: str, code: str = "") -> Unit:
    return Unit(key, code or f"{key}\n")


def test_merge_units_takes_one_sided_changes_and_additions() -> None:
    base = [u("a", "A0\n"), u("b", "B0\n")]
    ours = [u("a", "A1\n"), u("b", "B0\n"), u("c", "C\n")]
    theirs = [u("a", "A0\n"), u("b", "B1\n"), u("d", "D\n")]
    merged, conflicts = merge_units(base, ours, theirs)
    assert conflicts == []
    assert [(m.key, m.code) for m in merged] == [
        ("a", "A1\n"),
        ("b", "B1\n"),
        ("d", "D\n"),
        ("c", "C\n"),
    ]


def test_merge_units_deletions_and_conflicts() -> None:
    base = [u("a", "A0\n"), u("b", "B0\n")]
    ours = [u("b", "B0\n")]  # deleted a
    theirs = [u("a", "A0\n"), u("b", "B2\n")]
    merged, conflicts = merge_units(base, ours, theirs)
    assert [m.key for m in merged] == ["b"] and conflicts == []
    _, conflicts = merge_units(base, [u("a", "A1\n")], [u("a", "A2\n")])
    assert conflicts == ["a"]


def test_python_structural_merge_resolves_parallel_appends() -> None:
    py = PythonDriver()
    base = '"""Registry."""\n'
    ours = base + '\n\ndef register_add() -> str:\n    return "add"\n'
    theirs = base + '\n\ndef register_mul() -> str:\n    return "mul"\n'
    result = structural_merge(py, "registry.py", base, ours, theirs)
    assert result.clean
    assert "def register_add" in (
        result.source or ""
    ) and "def register_mul" in (result.source or "")


def test_python_structural_merge_detects_semantic_conflict() -> None:
    py = PythonDriver()
    base = "def f():\n    return 0\n"
    result = structural_merge(
        py, "f.py", base, "def f():\n    return 1\n", "def f():\n    return 2\n"
    )
    assert not result.clean and result.conflicts == ["def:f"]
    assert structural_merge(py, "f.py", base, None, base).conflicts
    assert (
        structural_merge(py, "f.py", base, "def f(:\n", base)
        .conflicts[0]
        .startswith("<parse error")
    )


def _task(
    task_id: str, modules: list[str], tests: list[str] | None = None
) -> TechnicalTask:
    return TechnicalTask(
        task_id=task_id,
        title=task_id,
        description="d",
        mutates_modules=modules,
        test_files=tests or [f"tests/{task_id}.py"],
    )


def test_module_lock_overlap_detection() -> None:
    a, b = _task("a", ["pkg/x.py"]), _task("b", ["pkg/x.py"])
    assert overlapping_paths(a, b) == ["pkg/x.py"]
    with pytest.raises(ModuleLockError):
        assert_no_module_overlap([a, b])
    assert overlapping_paths(_task("c", ["pkg"]), _task("d", ["pkg/y.py"])) == [
        "pkg",
        "pkg/y.py",
    ]
    assert_no_module_overlap(
        [_task("e", ["pkg/e.py"]), _task("f", ["pkg/f.py"])]
    )


def test_select_wave_caps_fan_out_and_respects_locks() -> None:
    tasks = [_task(f"t{i}", [f"m{i}.py"]) for i in range(5)] + [
        _task("dup", ["m0.py"])
    ]
    records = {t.task_id: TaskRecord(task_id=t.task_id) for t in tasks}
    wave = select_wave(tasks, records, 3)
    assert [t.task_id for t in wave] == ["t0", "t1", "t2"]

    for t in wave:
        records[t.task_id] = TaskRecord(
            task_id=t.task_id, status=TaskStatus.COMPLETED
        )
    records["t0"] = TaskRecord(task_id="t0", status=TaskStatus.BLOCKED)
    wave = select_wave(tasks, records, 3)
    assert [t.task_id for t in wave] == [
        "t3",
        "t4",
    ]  # "dup" waits: t0 (blocked) still holds m0.py
