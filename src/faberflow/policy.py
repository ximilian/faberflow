"""Trusted write policy for agent roles, built by the graph from the plan.

Policies never come from model output. Tool restrictions constrain what an
agent can do through Faberflow's tools; they do not sandbox executed code.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from faberflow.drivers import (
    ASTParseError,
    DuplicateSymbolError,
    LanguageDriver,
    SymbolNotFoundError,
)
from faberflow.state import ArchitecturePlan, InterfaceContract, TechnicalTask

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


def _check_contract_stub(
    contract: InterfaceContract, driver: LanguageDriver
) -> str | None:
    code = contract.stub_code.strip()
    if not code:
        return f"contract {contract.symbol}: stub_code is empty"
    source = (
        f"package stub\n\n{code}\n"
        if driver.name == "go" and not code.startswith("package ")
        else f"{code}\n"
    )
    try:
        driver.check_syntax(source, contract.module_path)
    except ASTParseError as exc:
        return (
            f"contract {contract.symbol} ({contract.module_path}): "
            f"invalid stub_code syntax: {exc.message}"
        )
    return None


def _check_assembled_contracts(
    contracts: list[InterfaceContract],
    driver: LanguageDriver,
    root: Path | None,
) -> list[str]:
    by_module: dict[str, list[InterfaceContract]] = {}
    for contract in contracts:
        if driver.handles(contract.module_path) and not is_protected(
            contract.module_path
        ):
            by_module.setdefault(contract.module_path, []).append(contract)
    errors: list[str] = []
    for module_path, group in by_module.items():
        target = (root / module_path) if root is not None else None
        if target is not None and target.is_file():
            source = target.read_text(encoding="utf-8")
        elif root is not None and target is not None:
            source = driver.new_file_header(root, target)
        else:
            source = "package stub\n\n" if driver.name == "go" else ""
        assembled = True
        for contract in group:
            try:
                source = driver.ensure_stub(
                    source, contract.symbol, contract.stub_code
                )
            except (
                ASTParseError,
                DuplicateSymbolError,
                SymbolNotFoundError,
                ValueError,
            ) as exc:
                errors.append(
                    f"contract {contract.symbol} ({module_path}): "
                    f"cannot apply stub_code: {exc}"
                )
                assembled = False
                break
        if assembled:
            errors.extend(driver.check_stub_module(source, module_path))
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
                        f"{task.task_id}: new module {rel} has no "
                        "InterfaceContract stub in `contracts` (PhaseRed "
                        "cannot create production files; add a contract stub "
                        f"for {rel} or list the task that creates it in "
                        "`depends_on`)"
                    )
    owned = {m for t in plan.tasks for m in t.mutates_modules}
    bad_modules: set[str] = set()
    for contract in plan.contracts:
        if contract.module_path not in owned:
            errors.append(
                f"contract {contract.symbol}: {contract.module_path} is not "
                "owned by any task"
            )
        if is_protected(contract.module_path):
            errors.append(f"contract {contract.symbol}: path is human-owned")
        if driver.handles(contract.module_path):
            stub_err = _check_contract_stub(contract, driver)
            if stub_err is not None:
                errors.append(stub_err)
                bad_modules.add(contract.module_path)
    valid_contracts = [
        c for c in plan.contracts if c.module_path not in bad_modules
    ]
    errors.extend(_check_assembled_contracts(valid_contracts, driver, root))
    return errors
