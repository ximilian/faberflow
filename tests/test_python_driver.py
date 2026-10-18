from __future__ import annotations

from pathlib import Path

import pytest

from faberflow.drivers import (
    ASTParseError,
    DuplicateSymbolError,
    PythonDriver,
    SymbolNotFoundError,
    detect_language,
    driver_class,
    get_driver,
)

SOURCE = '''"""Module doc."""

import os

LIMIT = 3


class Box:
    """A box."""

    size: int = 1

    def grow(self, n: int) -> int:
        """Grow."""
        return self.size + n


# helper comment
def helper(a):
    return a
'''


@pytest.fixture
def py() -> PythonDriver:
    return PythonDriver()


def test_get_driver() -> None:
    assert get_driver("python").name == "python"
    assert get_driver("go").name == "go"
    with pytest.raises(ValueError):
        get_driver("rust")


def test_driver_registry(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unsupported language"):
        driver_class("rust")
    assert detect_language(tmp_path) == "python"
    (tmp_path / "go.mod").write_text("module x\n")
    assert detect_language(tmp_path) == "go"


def test_python_new_file_header_is_empty(
    py: PythonDriver, tmp_path: Path
) -> None:
    assert py.new_file_header(tmp_path, tmp_path / "a.py") == ""


def test_inspect_exports_strips_bodies_but_keeps_docs(py: PythonDriver) -> None:
    out = py.inspect_exports(SOURCE, "m.py")
    assert '"""Module doc."""' in out
    assert "import os" in out
    assert "LIMIT = 3" in out
    assert (
        'def grow(self, n: int) -> int:\n        """Grow."""\n        ...'
        in out
    )
    assert "size: int = 1" in out
    assert "# helper comment" in out
    assert "return self.size" not in out


def test_replace_method_and_function(py: PythonDriver) -> None:
    out = py.replace_node(
        SOURCE,
        "grow",
        "def grow(self, n: int) -> int:\n    return n * 2\n",
        "Box",
    )
    assert "return n * 2" in out
    out = py.replace_node(
        out, "Box.grow", "def grow(self, n):\n    return 0\n", None
    )
    assert "return 0" in out
    out = py.replace_node(
        out, "helper", "def helper(a):\n    return -a\n", None
    )
    assert "# helper comment\ndef helper(a):\n    return -a" in out


@pytest.mark.parametrize(
    ("symbol", "code", "error"),
    [
        ("missing", "def missing(): ...", SymbolNotFoundError),
        ("helper", "x = 1", ValueError),
        ("helper", "def helper(:", ASTParseError),
    ],
    ids=["missing-symbol", "wrong-node-type", "syntax-error"],
)
def test_replace_node_errors(
    py: PythonDriver, symbol: str, code: str, error: type[Exception]
) -> None:
    with pytest.raises(error):
        py.replace_node(SOURCE, symbol, code, None)


def test_insert_positions(py: PythonDriver) -> None:
    out = py.insert_node(
        SOURCE, "Box", "def shrink(self):\n    return 0", "append"
    )
    assert out.index("def grow") < out.index("def shrink")
    out = py.insert_node(
        SOURCE, None, "def first():\n    return 1", "before:helper"
    )
    assert out.index("def first") < out.index("def helper")
    out = py.insert_node(SOURCE, None, "def last():\n    return 1", "append")
    assert out.rstrip().endswith("return 1")
    out = py.insert_node(SOURCE, None, "def top():\n    return 1", "prepend")
    assert (
        out.index("LIMIT = 3") < out.index("def top") < out.index("class Box")
    )


@pytest.mark.parametrize(
    ("code", "position", "error"),
    [
        ("def helper(): ...", "append", DuplicateSymbolError),
        ("def z(): ...", "middle", ValueError),
    ],
    ids=["duplicate-symbol", "bad-position"],
)
def test_insert_node_errors(
    py: PythonDriver, code: str, position: str, error: type[Exception]
) -> None:
    with pytest.raises(error):
        py.insert_node(SOURCE, None, code, position)


def test_insert_replaces_placeholder_body(py: PythonDriver) -> None:
    out = py.insert_node(
        "class A:\n    pass\n", "A", "def m(self):\n    return 1", "append"
    )
    assert "pass" not in out
    py.check_syntax(out, "a.py")


def test_upsert_module_statement(py: PythonDriver) -> None:
    out = py.upsert_module_statement(
        SOURCE, "constant", "LIMIT", "LIMIT: int = 5"
    )
    assert "LIMIT: int = 5" in out and "LIMIT = 3" not in out
    out = py.upsert_module_statement(
        SOURCE, "export", "__all__", '__all__ = ["Box"]'
    )
    assert (
        out.index("import os") < out.index("__all__") < out.index("class Box")
    )
    out = py.upsert_module_statement(
        SOURCE, "type_alias", "Size", "type Size = int"
    )
    assert "type Size = int" in out


def test_upsert_module_statement_places_after_referenced_defs(
    py: PythonDriver,
) -> None:
    out = py.upsert_module_statement(
        SOURCE, "variable", "_STEPS", "_STEPS = {1: helper}"
    )
    assert out.index("def helper") < out.index("_STEPS = {1: helper}")
    ns: dict[str, object] = {}
    exec(compile(out, "m.py", "exec"), ns)
    assert ns["_STEPS"] == {1: ns["helper"]}

    # Updating an earlier header constant so it references a function moves it
    # below that function instead of leaving a forward NameError in the header.
    header_first = py.upsert_module_statement(
        SOURCE, "variable", "_STEPS", "_STEPS: dict = {}"
    )
    assert header_first.index("_STEPS") < header_first.index("class Box")
    relocated = py.upsert_module_statement(
        header_first, "variable", "_STEPS", "_STEPS = {1: helper}"
    )
    assert relocated.index("def helper") < relocated.index(
        "_STEPS = {1: helper}"
    )
    assert relocated.count("_STEPS") == 1


@pytest.mark.parametrize(
    ("kind", "name", "code"),
    [
        ("constant", "OTHER", "LIMIT = 1"),
        ("bogus", "LIMIT", "LIMIT = 1"),
    ],
    ids=["name-mismatch", "unknown-kind"],
)
def test_upsert_module_statement_errors(
    py: PythonDriver, kind: str, name: str, code: str
) -> None:
    with pytest.raises(ValueError):
        py.upsert_module_statement(SOURCE, kind, name, code)


def test_add_import_merges_and_dedupes(py: PythonDriver) -> None:
    src = "from typing import Any\n\nx = 1\n"
    out = py.add_import(src, "from typing import cast")
    assert "from typing import Any, cast" in out
    assert py.add_import(out, "from typing import Any") == out
    out = py.add_import(out, "import os")
    assert out.index("import os") < out.index("x = 1")
    assert py.add_import(out, "import os") == out
    doc_only = '"""Doc."""\n'
    assert py.add_import(doc_only, "import os").startswith(
        '"""Doc."""\nimport os'
    )


@pytest.mark.parametrize("statement", ["x = 1", "def f(): ..."])
def test_add_import_rejects_non_imports(
    py: PythonDriver, statement: str
) -> None:
    with pytest.raises(ValueError):
        py.add_import("from typing import Any\n\nx = 1\n", statement)


@pytest.mark.parametrize(
    ("symbol", "expected"),
    [("Box.grow", True), ("LIMIT", True), ("Box.nope", False)],
)
def test_has_symbol(py: PythonDriver, symbol: str, expected: bool) -> None:
    assert py.has_symbol(SOURCE, symbol) is expected


def test_ensure_stub(py: PythonDriver) -> None:
    assert (
        py.ensure_stub(
            SOURCE, "helper", "def helper(): raise NotImplementedError"
        )
        == SOURCE
    )
    out = py.ensure_stub(
        SOURCE, "Box.open", "def open(self):\n    raise NotImplementedError"
    )
    assert "def open(self)" in out


def test_ensure_stub_hoists_imports_for_classes_and_methods(
    py: PythonDriver,
) -> None:
    first = (
        "from dataclasses import dataclass\n\n\n"
        "@dataclass(frozen=True)\n"
        "class First:\n"
        "    x: int\n"
    )
    second_stub = (
        "from dataclasses import dataclass\n"
        "from datetime import date\n\n"
        "@dataclass(frozen=True)\n"
        "class Second:\n"
        "    day: date\n"
    )
    out = py.ensure_stub(first, "Second", second_stub)
    assert out.count("from dataclasses import dataclass") == 1
    assert out.index("from datetime import date") < out.index("class First:")
    assert out.index("class First:") < out.index("class Second:")

    method_stub = (
        "from pathlib import Path\n\n"
        "def save(self, target: Path) -> None:\n"
        "    raise NotImplementedError\n"
    )
    out = py.ensure_stub(out, "Second.save", method_stub)
    assert out.index("from pathlib import Path") < out.index("class First:")
    assert "def save(self, target: Path) -> None:" in out
    py.check_syntax(out, "models.py")
    assert py.ensure_stub(out, "JustImport", "import sys\n") != out


def test_ensure_stub_keeps_one_module_docstring_and_all(
    py: PythonDriver,
) -> None:
    header = (
        '"""Value helpers."""\n\n'
        "from datetime import datetime\n\n"
        '__all__ = ["decode", "encode"]\n\n\n'
    )
    out = ""
    for name in ("encode", "decode"):
        out = py.ensure_stub(
            out,
            name,
            f"{header}def {name}(v: datetime) -> str:\n"
            "    raise NotImplementedError\n",
        )
    assert out.startswith('"""Value helpers."""')
    assert out.count("Value helpers.") == 1
    assert out.count("__all__") == 1
    assert out.count("from datetime import datetime") == 1
    assert out.index("__all__") < out.index("def encode")
    assert out.index("def encode") < out.index("def decode")
    ns: dict[str, object] = {}
    exec(compile(out, "values.py", "exec"), ns)
    assert ns["__doc__"] == "Value helpers."

    existing = "# license\nimport os\n"
    out = py.ensure_stub(existing, "encode", header + "def encode(): ...\n")
    assert "Value helpers." not in out
    assert out.startswith("# license\n")


def test_check_syntax_reports_location(py: PythonDriver) -> None:
    with pytest.raises(ASTParseError, match="line 2"):
        py.check_syntax("x = 1\ndef f(:\n", "bad.py")


def test_units_keys(py: PythonDriver) -> None:
    keys = [u.key for u in py.units(SOURCE, "m.py")]
    assert keys == [
        "docstring",
        "import:import os",
        "assign:LIMIT",
        "def:Box",
        "def:helper",
    ]
    assert py.render_units(py.units(SOURCE, "m.py")) == SOURCE


def test_test_file_detection_and_targets(py: PythonDriver) -> None:
    assert py.is_test_file("tests/test_x.py")
    assert py.is_test_file("pkg/x_test.py")
    assert py.is_test_file("tests/__init__.py")
    assert not py.is_test_file("pkg/x.py")
    assert py.test_targets(["b.py", "a.py", "README.md"]) == ["a.py", "b.py"]
