"""Trusted write policy for agent roles, built by the graph from the plan.

Policies never come from model output. Tool restrictions constrain what an
agent can do through Faberflow's tools; they do not sandbox executed code.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import PurePosixPath

from faberflow.drivers import LanguageDriver
from faberflow.state import ArchitecturePlan

# Build, dependency and test-runner configuration stays human-owned.
PROTECTED_NAMES = frozenset(
    {
        "pyproject.toml",
        "setup.py",
        "setup.cfg",
        "tox.ini",
        "pytest.ini",
        "requirements.txt",
        "uv.lock",
        "go.mod",
        "go.sum",
        "go.work",
        "Makefile",
    }
)
DOC_SUFFIXES = frozenset({".md"})


def is_protected(rel: str) -> bool:
    path = PurePosixPath(rel)
    hidden = any(part.startswith(".") for part in path.parts)
    return hidden or path.name in PROTECTED_NAMES


@dataclass(frozen=True)
class AccessPolicy:
    role: str
    writable: frozenset[str] = frozenset()
    docs: bool = False

    def can_write(self, rel: str) -> bool:
        if is_protected(rel):
            return False
        if rel in self.writable:
            return True
        path = PurePosixPath(rel)
        in_docs = path.parts[:1] == ("docs",) or rel == "README.md"
        return self.docs and in_docs and path.suffix in DOC_SUFFIXES

    def unexpected(self, changed: Iterable[str]) -> list[str]:
        return sorted(rel for rel in changed if not self.can_write(rel))

    @classmethod
    def read_only(cls, role: str) -> AccessPolicy:
        return cls(role)

    @classmethod
    def for_paths(cls, role: str, paths: Iterable[str]) -> AccessPolicy:
        return cls(role, frozenset(paths))

    @classmethod
    def for_docs(cls, role: str) -> AccessPolicy:
        return cls(role, docs=True)


def plan_errors(plan: ArchitecturePlan, driver: LanguageDriver) -> list[str]:
    """Ownership problems the scheduler and write policy cannot recover."""
    errors: list[str] = []
    earlier: set[str] = set()
    known = {t.task_id for t in plan.tasks}
    for task in plan.tasks:
        for dep in task.depends_on:
            if dep == task.task_id:
                errors.append(f"{task.task_id}: depends on itself")
            elif dep not in known:
                errors.append(f"{task.task_id}: depends_on unknown task {dep}")
            elif dep not in earlier:
                errors.append(
                    f"{task.task_id}: depends_on {dep}, which is listed "
                    "later; list dependencies before their dependants"
                )
        earlier.add(task.task_id)
        overlap = set(task.mutates_modules) & set(task.test_files)
        if overlap:
            errors.append(
                f"{task.task_id}: paths are both production and test: "
                f"{', '.join(sorted(overlap))}"
            )
        for rel in task.test_files:
            if not driver.is_test_file(rel):
                errors.append(f"{task.task_id}: {rel} is not a test file")
        for rel in task.mutates_modules:
            if driver.is_test_file(rel):
                errors.append(
                    f"{task.task_id}: {rel} is a test file; "
                    "list it in test_files"
                )
        for rel in (*task.mutates_modules, *task.test_files):
            if is_protected(rel):
                errors.append(f"{task.task_id}: {rel} is human-owned")
    owned = {m for t in plan.tasks for m in t.mutates_modules}
    for contract in plan.contracts:
        if contract.module_path not in owned:
            errors.append(
                f"contract {contract.symbol}: {contract.module_path} is not "
                "owned by any task"
            )
        if is_protected(contract.module_path):
            errors.append(f"contract {contract.symbol}: path is human-owned")
    return errors
