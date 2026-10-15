"""Module ownership locks and bounded parallel wave scheduling."""

from __future__ import annotations

from collections.abc import Iterable

from faberflow.state import TaskRecord, TaskStatus, TechnicalTask


class ModuleLockError(ValueError):
    pass


def _paths_overlap(a: str, b: str) -> bool:
    return (
        a == b
        or a.startswith(b.rstrip("/") + "/")
        or b.startswith(a.rstrip("/") + "/")
    )


def overlapping_paths(a: TechnicalTask, b: TechnicalTask) -> list[str]:
    pairs = [
        (x, y)
        for x in a.locked_paths
        for y in b.locked_paths
        if _paths_overlap(x, y)
    ]
    return sorted({p for pair in pairs for p in pair})


def assert_no_module_overlap(tasks: Iterable[TechnicalTask]) -> None:
    """Validate that no two parallel tasks declare overlapping module paths."""
    tasks = list(tasks)
    for i, first in enumerate(tasks):
        for second in tasks[i + 1 :]:
            shared = overlapping_paths(first, second)
            if shared:
                raise ModuleLockError(
                    f"tasks {first.task_id!r} and {second.task_id!r} "
                    f"both lock {', '.join(shared)}"
                )


def _status(records: dict[str, TaskRecord], task_id: str) -> TaskStatus | None:
    record = records.get(task_id)
    return record.status if record else None


def stranded_tasks(
    tasks: list[TechnicalTask], records: dict[str, TaskRecord]
) -> set[str]:
    """Pending tasks that can never start: a dependency failed or is stranded.

    Plan validation guarantees dependencies precede their dependants.
    """
    stranded: set[str] = set()
    for task in tasks:
        if _status(records, task.task_id) is not TaskStatus.PENDING:
            continue
        if any(
            _status(records, dep) is TaskStatus.FAILED or dep in stranded
            for dep in task.depends_on
        ):
            stranded.add(task.task_id)
    return stranded


def select_wave(
    tasks: list[TechnicalTask], records: dict[str, TaskRecord], max_fan_out: int
) -> list[TechnicalTask]:
    """Pick up to `max_fan_out` pending tasks (plan order) without lock overlap.

    A task waits until every task it depends on has completed. Locks of
    in-flight tasks count as taken. Blocked tasks keep their locks because
    their worktrees still hold unmerged mutations.
    """
    in_flight = [
        t
        for t in tasks
        if records.get(t.task_id)
        and records[t.task_id].status
        in (TaskStatus.RUNNING, TaskStatus.BLOCKED)
    ]
    wave: list[TechnicalTask] = []
    for task in tasks:
        record = records.get(task.task_id)
        if record is None or record.status is not TaskStatus.PENDING:
            continue
        if any(
            _status(records, dep) is not TaskStatus.COMPLETED
            for dep in task.depends_on
        ):
            continue
        if any(overlapping_paths(task, other) for other in (*in_flight, *wave)):
            continue
        wave.append(task)
        if len(wave) >= max_fan_out:
            break
    assert_no_module_overlap(wave)
    return wave
