from __future__ import annotations

from pathlib import Path

from faberflow.drivers.base import (
    ASTParseError,
    DuplicateSymbolError,
    FormatterError,
    LanguageDriver,
    SymbolNotFoundError,
    TestUnit,
    Unit,
)
from faberflow.drivers.go_driver import GoDriver
from faberflow.drivers.kotlin_driver import KotlinDriver
from faberflow.drivers.python_driver import PythonDriver
from faberflow.drivers.test_profiles import (
    GoTestProfile,
    KotlinTestProfile,
    PythonTestProfile,
    TestProfile,
)

_DRIVERS: dict[str, type[LanguageDriver]] = {
    "python": PythonDriver,
    "go": GoDriver,
    "kotlin": KotlinDriver,
}
LANGUAGES: tuple[str, ...] = tuple(_DRIVERS)
DEFAULT_LANGUAGE = "python"


def driver_class(language: str) -> type[LanguageDriver]:
    try:
        return _DRIVERS[language]
    except KeyError:
        raise ValueError(
            f"unsupported language {language!r}; "
            f"expected one of {sorted(_DRIVERS)}"
        ) from None


def get_driver(
    language: str, formatter: list[str] | None = None
) -> LanguageDriver:
    return driver_class(language)(formatter)


def detect_language(root: Path) -> str:
    for name, cls in _DRIVERS.items():
        if any((root / marker).is_file() for marker in cls.marker_files):
            return name
    return DEFAULT_LANGUAGE


__all__ = [
    "DEFAULT_LANGUAGE",
    "LANGUAGES",
    "ASTParseError",
    "DuplicateSymbolError",
    "FormatterError",
    "GoDriver",
    "GoTestProfile",
    "KotlinDriver",
    "KotlinTestProfile",
    "LanguageDriver",
    "PythonDriver",
    "PythonTestProfile",
    "SymbolNotFoundError",
    "TestProfile",
    "TestUnit",
    "Unit",
    "detect_language",
    "driver_class",
    "get_driver",
]
