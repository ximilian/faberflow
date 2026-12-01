"""Trusted write policy for agent roles, built by the graph from the plan.

Policies never come from model output. Tool restrictions constrain what an
agent can do through Faberflow's tools; they do not sandbox executed code.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from faberflow.contracts import contract_errors
from faberflow.drivers import LanguageDriver
from faberflow.state import (
    ArchitecturePlan,
    TechnicalTask,
    TestPlan,
    criterion_id,
)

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
        "build.gradle",
        "build.gradle.kts",
        "settings.gradle",
        "settings.gradle.kts",
        "gradle.properties",
        "gradlew",
        "gradlew.bat",
        "libs.versions.toml",
        "AndroidManifest.xml",
        "proguard-rules.pro",
        "local.properties",
    }
)
# Instrumented tests need a device, which the pipeline never provides; the
# root `gradle/` directory holds the wrapper and the version catalog.
PROTECTED_SOURCE_SETS = frozenset({"androidTest"})
PROTECTED_ROOT_DIRS = frozenset({"gradle"})
DOC_SUFFIXES = frozenset({".md"})
# Text a starved model writes when the schema demands a string and it has
# nothing left to say. Every field of such a plan is schema-valid, so nothing
# downstream rejects it: the gate approves a task no agent can execute.
PLACEHOLDER_WORDS = frozenset(
    {"placeholder", "todo", "tbd", "fixme", "changeme", "unset", "xxx"}
)
# A description shorter than this cannot say what to build. Kept low on
# purpose: the placeholder check above catches the exhausted-model case, and
# this floor must never reject a concise but real plan ("Implement calc.add."),
# because a false rejection costs a planning attempt out of three.
MIN_DESCRIPTION_WORDS = 3
_WORD = re.compile(r"[^0-9A-Za-z]+")


def is_protected(rel: str) -> bool:
    path = PurePosixPath(rel)
    hidden = any(part.startswith(".") for part in path.parts)
    return (
        hidden
        or path.name in PROTECTED_NAMES
        or bool(PROTECTED_SOURCE_SETS & set(path.parts[:-1]))
        or (path.parts[0] in PROTECTED_ROOT_DIRS and len(path.parts) > 1)
    )


def _words(value: str) -> list[str]:
    return [word for word in _WORD.split(value) if word]


def is_placeholder(value: str) -> bool:
    """Empty text, or nothing but stand-in tokens."""
    words = _words(value)
    return not words or all(w.lower() in PLACEHOLDER_WORDS for w in words)


def is_placeholder_path(rel: str) -> bool:
    """A file whose name is a stand-in (`tests/test_placeholder.py`)."""
    return bool(
        {w.lower() for w in _words(PurePosixPath(rel).stem)} & PLACEHOLDER_WORDS
    )


def _task_content_errors(task: TechnicalTask) -> list[str]:
    """Reject a schema-valid task that describes no work.

    Ownership and contract checks only prove a plan is *structurally* sound. A
    reasoning-starved model fills every required string with the same token
    (`placeholder`), points `mutates_modules` at a file it has just read and
    invents a test file, and that plan passes every other rule here. The human
    gate then sees one row with nothing to judge, approval dispatches it, and
    the builder spends its whole iteration budget searching for the literal
    word before blocking with "no files edited".

    These checks are the last cheap place to catch it: they cost no tokens and
    their messages go back to the architect as `plan_diagnostics`.
    """
    errors: list[str] = []
    if is_placeholder(task.title):
        errors.append(
            f"{task.task_id}: title is a placeholder, not a task name; "
            "name the units of work this task delivers"
        )
    if is_placeholder(task.description):
        errors.append(
            f"{task.task_id}: description is a placeholder; describe the "
            "behavior to implement and how it will be tested"
        )
    elif len(_words(task.description)) < MIN_DESCRIPTION_WORDS:
        errors.append(
            f"{task.task_id}: description is too short to execute "
            f"(fewer than {MIN_DESCRIPTION_WORDS} words); describe the "
            "behavior to implement and how it will be tested"
        )
    if not task.acceptance_criteria:
        errors.append(
            f"{task.task_id}: acceptance_criteria is empty; state the "
            "observable outcomes that prove the task is done"
        )
    else:
        stand_ins = [c for c in task.acceptance_criteria if is_placeholder(c)]
        if len(stand_ins) == len(task.acceptance_criteria):
            errors.append(
                f"{task.task_id}: acceptance_criteria are placeholders; "
                "state the observable outcomes that prove the task is done"
            )
    stand_ins = [
        rel
        for rel in (*task.mutates_modules, *task.test_files)
        if is_placeholder_path(rel)
    ]
    if stand_ins:
        errors.append(
            f"{task.task_id}: {', '.join(stand_ins)} names a placeholder, "
            "not the module the task implements or the test it writes"
        )
    return errors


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

    @classmethod
    def for_task(cls, role: str, task: TechnicalTask) -> AccessPolicy:
        """The builder owns both halves of the task: tests and modules."""
        return cls.for_paths(role, task.locked_paths)


def _transitive_dependencies(
    task_id: str, by_id: dict[str, TechnicalTask]
) -> set[str]:
    seen: set[str] = set()
    stack = list(by_id[task_id].depends_on) if task_id in by_id else []
    while stack:
        dep = stack.pop()
        if dep in seen or dep not in by_id:
            continue
        seen.add(dep)
        stack.extend(by_id[dep].depends_on)
    return seen


def _facade_errors(
    plan: ArchitecturePlan,
    driver: LanguageDriver,
    by_id: dict[str, TechnicalTask],
) -> list[str]:
    """A package facade must wait for every task writing that package.

    Its tests reach the re-exported implementations, which only exist once
    those tasks merged; run in parallel, it blocks on their stubs.
    """
    errors: list[str] = []
    for task in plan.tasks:
        deps = _transitive_dependencies(task.task_id, by_id)
        packages = sorted(
            {
                package
                for rel in task.mutates_modules
                if (package := driver.package_facade(rel)) is not None
            }
        )
        for package in packages:
            missing = [
                other.task_id
                for other in plan.tasks
                if other.task_id != task.task_id
                and other.task_id not in deps
                # Never demand a cycle: that task builds on the facade.
                and task.task_id
                not in _transitive_dependencies(other.task_id, by_id)
                and any(
                    driver.handles(rel)
                    and not driver.is_test_file(rel)
                    and PurePosixPath(rel).is_relative_to(package)
                    for rel in other.mutates_modules
                )
            ]
            if missing:
                errors.append(
                    f"{task.task_id}: re-exports package {package} but does "
                    f"not depend on {', '.join(missing)}, which write "
                    "modules in it; list them earlier and add them to "
                    "`depends_on`, since the facade's tests run their code"
                )
    return errors


_STUB_BODY = re.compile(r"NotImplementedError|\bpanic\(|\bTODO\(")


def _callable_stubs(task: TechnicalTask, plan: ArchitecturePlan) -> set[str]:
    """Names of the stubs in the task's modules that fail when called."""
    owned = set(task.mutates_modules)
    return {
        stub.symbol
        for contract in plan.contracts
        if contract.module_path in owned
        for stub in contract.symbols
        if _STUB_BODY.search(stub.code)
    }


def _task_prose(task: TechnicalTask, plan: ArchitecturePlan) -> str:
    """What the task says about the code it calls."""
    owned = set(task.mutates_modules)
    parts = [
        task.description,
        *task.acceptance_criteria,
        *task.signatures,
        *task.mock_behaviors,
    ]
    for contract in plan.contracts:
        if contract.module_path in owned:
            for stub in contract.symbols:
                parts.extend([stub.description, stub.mock_behavior])
    return "\n".join(parts)


def _mentions(prose: str, symbol: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(symbol)}\b", prose) is not None


def _sibling_stub_errors(
    plan: ArchitecturePlan, by_id: dict[str, TechnicalTask]
) -> list[str]:
    """A task that calls a sibling's stubbed code must wait for the sibling.

    Parallel tasks only share stubs, and a stub raises when called. A task
    whose description names a sibling's unimplemented function would have its
    tests end in `NotImplementedError` no matter what its builder does.
    """
    order = {t.task_id: i for i, t in enumerate(plan.tasks)}
    prose = {t.task_id: _task_prose(t, plan) for t in plan.tasks}
    stubs = {t.task_id: _callable_stubs(t, plan) for t in plan.tasks}
    uses: dict[tuple[str, str], list[str]] = {}
    for task in plan.tasks:
        own = stubs[task.task_id]
        for other in plan.tasks:
            if other.task_id == task.task_id:
                continue
            called = sorted(
                s
                for s in stubs[other.task_id] - own
                if _mentions(prose[task.task_id], s)
            )
            if called:
                uses[(task.task_id, other.task_id)] = called
    errors: list[str] = []
    for (task_id, other_id), called in sorted(uses.items()):
        if other_id in _transitive_dependencies(task_id, by_id):
            continue
        if task_id in _transitive_dependencies(other_id, by_id):
            continue
        if (other_id, task_id) in uses and order[other_id] > order[task_id]:
            # Mutual references cannot both be ordered; the later task is told.
            continue
        errors.append(
            f"{task_id}: uses {', '.join(called)} from {other_id}, which "
            "are unimplemented stubs while the tasks run in parallel, so its "
            f"tests would fail; list {other_id} earlier and add it to "
            "`depends_on`, or stop the task calling that code (inject it "
            "and fake it in the tests)"
        )
    return errors


def plan_errors(
    plan: ArchitecturePlan,
    driver: LanguageDriver,
    existing_files: Iterable[str] | None = None,
    *,
    root: Path | None = None,
) -> list[str]:
    """Ownership problems the scheduler and write policy cannot recover."""
    errors: list[str] = []
    earlier: set[str] = set()
    known = {t.task_id for t in plan.tasks}
    by_id = {t.task_id: t for t in plan.tasks}
    contract_modules = {c.module_path for c in plan.contracts}
    existing = set(existing_files) if existing_files is not None else None
    if is_placeholder(plan.overview):
        errors.append(
            "overview is a placeholder; summarise how the objective is "
            "split across the tasks"
        )
    for task in plan.tasks:
        errors.extend(_task_content_errors(task))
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
        if existing is not None:
            dep_modules = {
                m
                for dep_id in _transitive_dependencies(task.task_id, by_id)
                for m in by_id[dep_id].mutates_modules
            }
            for rel in task.mutates_modules:
                if (
                    driver.handles(rel)
                    and not driver.is_test_file(rel)
                    and not is_protected(rel)
                    and rel not in existing
                    and rel not in contract_modules
                    and rel not in dep_modules
                ):
                    errors.append(
                        f"{task.task_id}: new module {rel} has no module "
                        "contract in `contracts` (the builder's tests import "
                        "it, so it must exist as a stub; add a contract for "
                        f"{rel} or list the task that creates it in "
                        "`depends_on`)"
                    )
    errors.extend(_facade_errors(plan, driver, by_id))
    errors.extend(_sibling_stub_errors(plan, by_id))
    owned = {m for t in plan.tasks for m in t.mutates_modules}
    for contract in plan.contracts:
        if contract.module_path not in owned:
            errors.append(
                f"contract {contract.module_path}: not owned by any task"
            )
        if is_protected(contract.module_path):
            errors.append(f"contract {contract.module_path}: human-owned")
    errors.extend(
        contract_errors(
            [c for c in plan.contracts if not is_protected(c.module_path)],
            driver,
            root,
        )
    )
    return errors


def case_plan_errors(
    plan: ArchitecturePlan, test_plans: Iterable[TestPlan]
) -> list[str]:
    """Coverage problems that make a test plan unusable as a reference."""
    errors: list[str] = []
    by_task: dict[str, TestPlan] = {}
    for test_plan in test_plans:
        if test_plan.task_id in by_task:
            errors.append(f"{test_plan.task_id}: more than one test plan")
        by_task[test_plan.task_id] = test_plan
    known = {t.task_id for t in plan.tasks}
    for task_id in sorted(set(by_task) - known):
        errors.append(f"{task_id}: test plan for an unknown task")
    for task in plan.tasks:
        test_plan = by_task.get(task.task_id)
        if test_plan is None:
            errors.append(f"{task.task_id}: no test plan")
            continue
        criteria = {
            criterion_id(i) for i in range(len(task.acceptance_criteria))
        }
        covered = {c.criterion for c in test_plan.cases}
        for ref in sorted(covered - criteria):
            errors.append(
                f"{task.task_id}: cases reference unknown criterion {ref} "
                f"(the task has {', '.join(sorted(criteria)) or 'none'})"
            )
        for ref in sorted(criteria - covered, key=lambda r: int(r[2:])):
            errors.append(f"{task.task_id}: criterion {ref} has no test case")
        for case in test_plan.cases:
            for name in ("given", "when", "then"):
                if is_placeholder(getattr(case, name)):
                    errors.append(
                        f"{task.task_id}: {case.case_id}.{name} is a "
                        "placeholder"
                    )
    return errors
