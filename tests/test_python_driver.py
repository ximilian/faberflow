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


def test_python_new_module_holds_only_the_docstring(
    py: PythonDriver, tmp_path: Path
) -> None:
    assert py.new_module(tmp_path, "a.py", "") == ""
    assert py.new_module(None, "a.py", " Values. ") == '"""Values."""\n'
    with pytest.raises(ValueError, match='"""'):
        py.new_module(None, "a.py", 'say """hi"""')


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


@pytest.mark.parametrize(
    ("symbol", "code"),
    [
        ("f", "def f(a: int) -> int:\n    raise NotImplementedError"),
        (
            "f",
            'async def f():\n    """Doc."""\n    raise NotImplementedError()',
        ),
        ("Box.open", "def open(self) -> None:\n    ..."),
        ("LIMIT", "LIMIT: int = 3"),
        ("Size", "type Size = int"),
        (
            "Box",
            "@dataclass\nclass Box:\n    '''A box.'''\n\n    size: int = 1\n"
            "    KIND = 'box'\n\n"
            "    def grow(self) -> int:\n        raise NotImplementedError\n",
        ),
    ],
    ids=["function", "async-doc", "method", "constant", "alias", "class"],
)
def test_stub_errors_accepts_single_stub_declarations(
    py: PythonDriver, symbol: str, code: str
) -> None:
    assert py.stub_errors(symbol, code) == []


@pytest.mark.parametrize(
    ("symbol", "code", "message"),
    [
        ("f", "def f(:", "invalid syntax"),
        (
            "f",
            "from x import y\n\ndef f():\n    raise NotImplementedError",
            "imports belong",
        ),
        # Regression: a whole module per symbol used to be merged heuristically.
        (
            "f",
            '"""Doc."""\n__all__ = ["f"]\ndef f():\n    raise NotImplementedError',
            "exactly one declaration",
        ),
        ("f", "def g():\n    raise NotImplementedError", "expected 'f'"),
        (
            "Box.open",
            "class Box:\n    def open(self):\n        raise NotImplementedError",
            "single `def open` method",
        ),
        ("f", "def f():\n    return 1", "raise NotImplementedError"),
        ("f", "def f():\n    pass", "raise NotImplementedError"),
        (
            "Box",
            "class Box:\n    def m(self):\n        return 1",
            "Box.m: body",
        ),
        ("Box", "class Box:\n    if True:\n        x = 1", "class bodies"),
        ("LIMIT", "OTHER = 3", "assignment of 'LIMIT'"),
    ],
    ids=[
        "syntax",
        "import",
        "whole-module",
        "wrong-name",
        "method-as-class",
        "implemented",
        "pass-body",
        "implemented-method",
        "class-logic",
        "wrong-assignment",
    ],
)
def test_stub_errors_rejects_anything_but_one_stub(
    py: PythonDriver, symbol: str, code: str, message: str
) -> None:
    errors = py.stub_errors(symbol, code)
    assert any(message in e for e in errors), errors


def test_set_exports_extends_a_literal_all(py: PythonDriver) -> None:
    assert py.set_exports(SOURCE, []) == SOURCE
    out = py.set_exports(SOURCE, ["Box", "helper"])
    assert '__all__ = ["Box", "helper"]' in out
    assert out.index("import os") < out.index("__all__")
    out = py.set_exports(out, ["helper", "LIMIT"])
    assert '__all__ = ["Box", "helper", "LIMIT"]' in out
    assert out.count("__all__") == 1
    assert py.set_exports(out, ["Box"]) == out
    with pytest.raises(ValueError, match="non-literal"):
        py.set_exports("__all__ = names()\n", ["x"])


def test_signatures_ignore_bodies_and_values(py: PythonDriver) -> None:
    sigs = py.signatures(SOURCE)
    assert sigs == {
        "LIMIT": "LIMIT",
        "Box": "class Box()",
        "Box.size": "size: int",
        "Box.grow": "def grow(self, n: int) -> int",
        "helper": "def helper(a)",
    }
    implemented = SOURCE.replace("return a", "return a * 2").replace(
        "LIMIT = 3", "LIMIT = 4"
    )
    assert py.signatures(implemented) == sigs
    decorated = py.signatures(
        "@dataclass(frozen=True)\nclass P(Base, metaclass=M):\n"
        "    @property\n    async def x(self) -> int: ...\n"
    )
    assert (
        decorated["P"] == "@dataclass(frozen=True) class P(Base, metaclass=M)"
    )
    assert decorated["P.x"] == "@property async def x(self) -> int"


@pytest.mark.parametrize(
    ("key", "public"),
    [
        ("Box.grow", True),
        ("Box.__init__", True),
        ("_helper", False),
        ("_Box.grow", False),
        ("Box._cache", False),
    ],
)
def test_is_public(py: PythonDriver, key: str, public: bool) -> None:
    assert py.is_public(key) is public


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


def test_package_facade_is_the_package_of_an_init_module(
    py: PythonDriver,
) -> None:
    assert py.package_facade("src/pkg/__init__.py") == "src/pkg"
    assert py.package_facade("src/pkg/mod.py") is None
    assert py.package_facade("tests/__init__.py") is None


def test_python_driver_test_repair_violations(py: PythonDriver) -> None:
    before = (
        "import pytest\n\n"
        "def test_one():\n    assert 1 == 1\n\n"
        "def test_two():\n    with pytest.raises(ValueError):\n        int('x')\n"
    )
    assert py.test_repair_violations(before, before, "tests/test_x.py") == []

    deleted = "def test_one():\n    assert 1 == 1\n"
    assert any(
        "removed or renamed test case(s): test_two" in v
        for v in py.test_repair_violations(before, deleted, "tests/test_x.py")
    )

    skipped = (
        "import pytest\n\n"
        "@pytest.mark.skip\ndef test_one():\n    assert 1 == 1\n\n"
        "def test_two():\n    with pytest.raises(ValueError):\n        int('x')\n"
    )
    assert any(
        "added skip/xfail marker" in v
        for v in py.test_repair_violations(before, skipped, "tests/test_x.py")
    )

    emptied = (
        "import pytest\n\n"
        "def test_one():\n    assert True\n\n"
        "def test_two():\n    with pytest.raises(ValueError):\n        int('x')\n"
    )
    assert any(
        "removed all assertions/checks" in v
        for v in py.test_repair_violations(before, emptied, "tests/test_x.py")
    )

    cls_before = (
        "import unittest\nimport pytest\n\n"
        "class TestSuite:\n"
        "    def test_a(self):\n        assert 1 == 1\n\n"
        "class CalcChecks(unittest.TestCase):\n"
        "    def test_b(self):\n        self.assertEqual(1, 1)\n"
    )
    cls_skipped = (
        "import unittest\nimport pytest\n\n"
        "@pytest.mark.skip\n"
        "class TestSuite:\n"
        "    def test_a(self):\n        assert 1 == 1\n\n"
        "class CalcChecks(unittest.TestCase):\n"
        "    def test_b(self):\n        self.assertEqual(1, 1)\n"
    )
    assert any(
        "TestSuite.test_a added skip/xfail marker(s): @pytest.mark.skip" in v
        for v in py.test_repair_violations(
            cls_before, cls_skipped, "tests/test_x.py"
        )
    )

    testcase_deleted = (
        "import unittest\nimport pytest\n\n"
        "class TestSuite:\n"
        "    def test_a(self):\n        assert 1 == 1\n\n"
        "class CalcChecks(unittest.TestCase):\n"
        "    pass\n"
    )
    assert any(
        "removed or renamed test case(s): CalcChecks.test_b" in v
        for v in py.test_repair_violations(
            cls_before, testcase_deleted, "tests/test_x.py"
        )
    )
