from __future__ import annotations

from pathlib import Path

from faberflow.contracts import contract_errors
from faberflow.drivers.python_driver import PythonDriver
from faberflow.state import ModuleContract, SymbolStub

EXISTING = "class Box:\n    def size(self) -> int:\n        return 1\n"


def _errors(tmp_path: Path, *stubs: SymbolStub) -> list[str]:
    module = tmp_path / "pkg" / "box.py"
    module.parent.mkdir()
    module.write_text(EXISTING, encoding="utf-8")
    contract = ModuleContract(module_path="pkg/box.py", symbols=list(stubs))
    return contract_errors([contract], PythonDriver(), tmp_path)


def test_new_member_of_existing_type_is_accepted(tmp_path: Path) -> None:
    stub = SymbolStub(
        symbol="Box.grow",
        code="def grow(self) -> int:\n    raise NotImplementedError\n",
    )
    assert _errors(tmp_path, stub) == []


def test_changed_signature_of_existing_symbol_is_rejected(
    tmp_path: Path,
) -> None:
    stub = SymbolStub(
        symbol="Box.size",
        code="def size(self, unit: str) -> int:\n    raise NotImplementedError\n",
    )
    errors = _errors(tmp_path, stub)
    assert len(errors) == 1
    assert "different signature" in errors[0]


def test_member_added_inside_existing_class_is_rejected(
    tmp_path: Path,
) -> None:
    stub = SymbolStub(
        symbol="Box",
        code=(
            "class Box:\n"
            "    def size(self) -> int:\n        raise NotImplementedError\n"
            "    def grow(self) -> int:\n        raise NotImplementedError\n"
        ),
    )
    errors = _errors(tmp_path, stub)
    assert any("would not be stubbed" in e for e in errors)
