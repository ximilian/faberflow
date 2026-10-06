from __future__ import annotations

from faberflow.drivers.base import (
    ASTParseError,
    DuplicateSymbolError,
    FormatterError,
    LanguageDriver,
    SymbolNotFoundError,
    Unit,
)
from faberflow.drivers.go_driver import GoDriver
from faberflow.drivers.python_driver import PythonDriver

_DRIVERS: dict[str, type[LanguageDriver]] = {"python": PythonDriver, "go": GoDriver}


def get_driver(language: str, formatter: list[str] | None = None) -> LanguageDriver:
    try:
        return _DRIVERS[language](formatter)
    except KeyError:
        raise ValueError(f"unsupported language {language!r}; expected one of {sorted(_DRIVERS)}") from None


__all__ = [
    "ASTParseError",
    "DuplicateSymbolError",
    "FormatterError",
    "GoDriver",
    "LanguageDriver",
    "PythonDriver",
    "SymbolNotFoundError",
    "Unit",
    "get_driver",
]
