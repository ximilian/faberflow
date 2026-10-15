from __future__ import annotations

import pytest

from faberflow.drivers import PythonDriver, Unit
from faberflow.merge import merge_units, structural_merge
from faberflow.scheduler import (
    ModuleLockError,
    assert_no_module_overlap,
    overlapping_paths,
    select_wave,
    stranded_tasks,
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
        "parse"
        in (structural_merge(py, "f.py", base, "def f(:\n", base).conflicts[0])
    )


def test_python_merge_one_sided_change_is_preserved_exactly() -> None:
    py = PythonDriver()
    base = 'X = """a\nb"""\n'
    ours = 'X = """a  \nb"""\n'
    assert structural_merge(py, "x.py", base, ours, base).source == ours
    assert structural_merge(py, "x.py", base, base, ours).source == ours
    assert structural_merge(py, "x.py", base, ours, ours).source == ours


def test_python_merge_keeps_literal_whitespace_conflicts() -> None:
    py = PythonDriver()
    base = 'X = """a\nb"""\n\n\ndef f():\n    pass\n'
    ours = base.replace("a\n", "a \n") + "\n\ndef g():\n    pass\n"
    theirs = base.replace("a\n", "a  \n") + "\n\ndef h():\n    pass\n"
    result = structural_merge(py, "x.py", base, ours, theirs)
    assert result.conflicts == ["assign:X"]


def test_python_merge_conflicts_on_two_sided_statement_edits() -> None:
    py = PythonDriver()
    base = 'events = []\nif True:\n    events.append("base")\n'
    ours = base.replace('"base"', '"ours"')
    theirs = base.replace('"base"', '"theirs"')
    result = structural_merge(py, "x.py", base, ours, theirs)
    assert not result.clean
    assert "stable identity" in result.conflicts[0]


def test_python_merge_one_sided_statement_edit_with_other_additions() -> None:
    py = PythonDriver()
    base = 'if True:\n    x = "base"\n'
    ours = base.replace('"base"', '"ours"')
    theirs = base + "\n\ndef g():\n    pass\n"
    result = structural_merge(py, "x.py", base, ours, theirs)
    assert result.clean
    source = result.source or ""
    assert source.count("if True") == 1 and '"ours"' in source
    assert "def g" in source


def test_merge_units_conflicts_on_two_sided_reorder() -> None:
    base = [u("a"), u("b"), u("c")]
    _, conflicts = merge_units(
        base, [u("b"), u("a"), u("c")], [u("a"), u("c"), u("b")]
    )
    assert conflicts == ["<declarations reordered on both sides>"]
    merged, conflicts = merge_units(
        base, [u("a"), u("b"), u("c"), u("d")], [u("c"), u("a"), u("b")]
    )
    assert not conflicts
    # `d` follows its own-side predecessor `c`.
    assert [m.key for m in merged] == ["c", "d", "a", "b"]


def test_merge_units_rejects_duplicate_keys() -> None:
    _, conflicts = merge_units([], [u("a"), u("a")], [u("b")])
    assert conflicts == ["<duplicate unit a>"]


def _task(
    task_id: str,
    modules: list[str],
    tests: list[str] | None = None,
    depends_on: list[str] | None = None,
) -> TechnicalTask:
    return TechnicalTask(
        task_id=task_id,
        title=task_id,
        description="d",
        mutates_modules=modules,
        test_files=tests or [f"tests/{task_id}.py"],
        depends_on=depends_on or [],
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


def _records(**statuses: TaskStatus) -> dict[str, TaskRecord]:
    return {k: TaskRecord(task_id=k, status=v) for k, v in statuses.items()}


def test_select_wave_waits_for_dependencies_to_complete() -> None:
    tasks = [
        _task("core", ["core.py"]),
        _task("a", ["a.py"], depends_on=["core"]),
        _task("free", ["free.py"]),
    ]
    pending = TaskStatus.PENDING
    records = _records(core=pending, a=pending, free=pending)
    assert [t.task_id for t in select_wave(tasks, records, 3)] == [
        "core",
        "free",
    ]

    for status in (TaskStatus.RUNNING, TaskStatus.BLOCKED):
        records = _records(core=status, a=pending, free=TaskStatus.COMPLETED)
        assert select_wave(tasks, records, 3) == []

    records = _records(
        core=TaskStatus.COMPLETED, a=pending, free=TaskStatus.COMPLETED
    )
    assert [t.task_id for t in select_wave(tasks, records, 3)] == ["a"]


def test_stranded_tasks_follow_failed_dependencies_transitively() -> None:
    tasks = [
        _task("core", ["core.py"]),
        _task("a", ["a.py"], depends_on=["core"]),
        _task("b", ["b.py"], depends_on=["a"]),
        _task("free", ["free.py"]),
    ]
    pending = TaskStatus.PENDING
    records = _records(
        core=TaskStatus.FAILED, a=pending, b=pending, free=pending
    )
    assert stranded_tasks(tasks, records) == {"a", "b"}
    records = _records(
        core=TaskStatus.BLOCKED, a=pending, b=pending, free=pending
    )
    assert stranded_tasks(tasks, records) == set()
