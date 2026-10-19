"""Interface contracts: validate and pre-stub the architect's module contracts.

The architect only fills in fields (doc, imports, exports, one declaration
per symbol); the language driver decides what they mean and how the module is
laid out, so stubs are built deterministically instead of merged from
free-form snippets.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from faberflow import git
from faberflow.drivers import (
    ASTParseError,
    DuplicateSymbolError,
    LanguageDriver,
    SymbolNotFoundError,
)
from faberflow.paths import PathSecurityError, resolve_in_root
from faberflow.state import ModuleContract

_BUILD_ERRORS = (
    ASTParseError,
    DuplicateSymbolError,
    PathSecurityError,
    SymbolNotFoundError,
    ValueError,
)


def build_module(
    driver: LanguageDriver, root: Path | None, contract: ModuleContract
) -> str:
    """Stubbed source of the module; existing symbols are never overwritten."""
    target = (
        resolve_in_root(root, contract.module_path, write=True)
        if root is not None
        else None
    )
    if target is not None and target.is_file():
        source = target.read_text(encoding="utf-8")
    else:
        source = driver.new_module(root, contract.module_path, contract.doc)
    for statement in contract.imports:
        source = driver.add_import(source, statement)
    source = driver.set_exports(source, contract.exports)
    # Classes before their methods; otherwise the architect's order.
    for stub in sorted(contract.symbols, key=lambda s: "." in s.symbol):
        if not driver.has_symbol(source, stub.symbol):
            source = driver.insert_stub(source, stub.symbol, stub.code)
    return source


def contract_errors(
    contracts: list[ModuleContract],
    driver: LanguageDriver,
    root: Path | None,
) -> list[str]:
    """Why the contracts cannot be stubbed into importable modules."""
    errors: list[str] = []
    built: dict[str, str] = {}
    for contract in contracts:
        label = f"contract {contract.module_path}"
        if not driver.handles(contract.module_path) or driver.is_test_file(
            contract.module_path
        ):
            errors.append(f"{label}: not a {driver.name} source module")
            continue
        stub_errors = [
            f"{label} :: {stub.symbol}: {error}"
            for stub in contract.symbols
            for error in driver.stub_errors(stub.symbol, stub.code)
        ]
        if stub_errors:
            errors.extend(stub_errors)
            continue
        try:
            source = build_module(driver, root, contract)
            driver.check_syntax(source, contract.module_path)
        except _BUILD_ERRORS as exc:
            errors.append(f"{label}: cannot build the module: {exc}")
            continue
        built[contract.module_path] = source
        errors.extend(
            f"{label}: export {name!r} is not defined in the module"
            for name in contract.exports
            if not driver.binds(source, name)
        )
    errors.extend(driver.check_modules(root, built))
    return errors


def apply_contracts(
    driver: LanguageDriver, root: Path, contracts: list[ModuleContract]
) -> list[str]:
    """Write the stubbed modules into `root`; idempotent across replays."""
    touched: list[str] = []
    for contract in contracts:
        path = resolve_in_root(root, contract.module_path, write=True)
        existing = path.read_text(encoding="utf-8") if path.is_file() else None
        source = build_module(driver, root, contract)
        if source == existing:
            continue
        source = driver.format(source, contract.module_path, root)
        driver.check_syntax(source, contract.module_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
        touched.append(contract.module_path)
    return touched


def interface_violations(
    driver: LanguageDriver,
    root: Path,
    modules: Iterable[str],
    contracts: list[ModuleContract],
    base_commit: str,
) -> list[str]:
    """How `modules` broke the interface they had at `base_commit`.

    Contracted declarations (and members of contracted types) must keep their
    signature; other public declarations must not disappear. Enforced here
    rather than by restricting how agents may edit files.
    """
    symbols = {c.module_path: [s.symbol for s in c.symbols] for c in contracts}
    errors: list[str] = []
    for rel in sorted(modules):
        if not driver.handles(rel) or driver.is_test_file(rel):
            continue
        before = git.file_at(root, base_commit, rel)
        if before is None:
            continue
        path = root / rel
        if not path.is_file():
            errors.append(f"{rel}: the module was deleted")
            continue
        try:
            old = driver.signatures(before)
            new = driver.signatures(path.read_text(encoding="utf-8"))
        except ASTParseError, SyntaxError:
            # Syntax errors are reported (and recovered) separately.
            continue
        contracted = symbols.get(rel, [])
        for key, signature in sorted(old.items()):
            frozen = any(
                key == s or key.startswith(f"{s}.") for s in contracted
            )
            if key not in new:
                if frozen or driver.is_public(key):
                    errors.append(f"{rel}: `{key}` was removed")
            elif frozen and new[key] != signature:
                errors.append(
                    f"{rel}: contract `{key}` changed from `{signature}` "
                    f"to `{new[key]}`"
                )
    return errors
