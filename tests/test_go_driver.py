from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from faberflow.drivers import (
    ASTParseError,
    DuplicateSymbolError,
    GoDriver,
    SymbolNotFoundError,
)
from faberflow.drivers import go_driver as go_module
from faberflow.drivers.go_driver import GoToolchainError
from faberflow.execution import ProcessResult
from faberflow.merge import structural_merge

pytestmark = [
    pytest.mark.go,
    pytest.mark.skipif(
        shutil.which("go") is None or shutil.which("gofmt") is None,
        reason="Go toolchain missing",
    ),
]

SOURCE = """// Package shapes does things.
package shapes

import "fmt"

// Box is a box.
type Box struct {
	Size int
}

// Grow grows.
func (b *Box) Grow(n int) int {
	return b.Size + n
}

const (
	Small = 1
	Large = 2
)

func Describe(b Box) string { return fmt.Sprint(b.Size) }
"""


@pytest.fixture
def go() -> GoDriver:
    return GoDriver()


def test_new_module_package_resolution(go: GoDriver, tmp_path: Path) -> None:
    assert go.new_module(tmp_path, "main.go", "") == "package main\n\n"
    assert go.new_module(None, "x/y.go", "") == "package stub\n\n"
    (tmp_path / "My-Pkg").mkdir()
    assert (
        go.new_module(tmp_path, "My-Pkg/x.go", "Package mypkg does x.")
        == "// Package mypkg does x.\npackage mypkg\n\n"
    )
    (tmp_path / "shapes").mkdir()
    (tmp_path / "shapes" / "a.go").write_text("package geometry\n")
    assert go.new_module(tmp_path, "shapes/b.go", "") == "package geometry\n\n"


@pytest.mark.parametrize(
    ("symbol", "code", "message"),
    [
        ("Area", 'func Area() int {\n\tpanic("not implemented")\n}', ""),
        (
            "Box.Grow",
            'func (b *Box) Grow(n int) int { panic("todo") }',
            "",
        ),
        ("Box", "type Box struct {\n\tSize int\n}", ""),
        ("Small", "const Small = 1", ""),
        ("Area", "func Area() int {\n\treturn 1\n}", "panic"),
        ("Area", 'import "fmt"\n\nfunc Area() {}', "imports belong"),
        (
            "Area",
            "type A int\n\nfunc Area() { panic(1) }",
            "exactly one declaration",
        ),
        ("Box.Grow", 'func Grow() { panic("x") }', "must declare Box.Grow"),
        ("Area", "func Area( {", "invalid syntax"),
    ],
)
def test_stub_errors(
    go: GoDriver, symbol: str, code: str, message: str
) -> None:
    errors = go.stub_errors(symbol, code)
    if message:
        assert any(message in e for e in errors), errors
    else:
        assert errors == []


def _box_contract():
    from faberflow.state import ModuleContract, SymbolStub

    return ModuleContract(
        module_path="shapes/box.go",
        doc="Package shapes has boxes.",
        imports=['"fmt"'],
        symbols=[
            SymbolStub(
                symbol="Box.String",
                code='func (b Box) String() string { panic("todo") }',
            ),
            SymbolStub(symbol="Box", code="type Box struct{ Size int }"),
            SymbolStub(
                symbol="Describe",
                code='func Describe(b Box) string { panic(fmt.Sprint("x")) }',
            ),
        ],
    )


def test_contract_module_build(go: GoDriver, tmp_path: Path) -> None:
    from faberflow.contracts import apply_contracts, contract_errors

    (tmp_path / "go.mod").write_text("module example.com/m\n\ngo 1.22\n")
    contract = _box_contract()
    assert contract_errors([contract], go, tmp_path) == []

    def export_errors(*names: str) -> list[str]:
        exported = contract.model_copy(update={"exports": list(names)})
        return contract_errors([exported], go, tmp_path)

    assert export_errors("Box", "Describe") == []
    assert any("capitalised" in e for e in export_errors("box"))
    assert any(
        "'Missing' is not defined" in e for e in export_errors("Missing")
    )

    assert apply_contracts(go, tmp_path, [contract]) == ["shapes/box.go"]
    content = (tmp_path / "shapes" / "box.go").read_text()
    assert content.startswith("// Package shapes has boxes.\npackage shapes")
    assert content.index("type Box") < content.index("func (b Box) String")
    assert apply_contracts(go, tmp_path, [contract]) == []


def test_contracts_are_compiled_with_an_overlay(
    go: GoDriver, tmp_path: Path
) -> None:
    from faberflow.contracts import contract_errors
    from faberflow.state import SymbolStub

    (tmp_path / "go.mod").write_text("module example.com/m\n\ngo 1.22\n")
    (tmp_path / "shapes").mkdir()
    (tmp_path / "shapes" / "old.go").write_text(
        "package shapes\n\ntype Circle struct{}\n"
    )
    contract = _box_contract()
    assert contract_errors([contract], go, tmp_path) == []
    assert not (tmp_path / "shapes" / "box.go").exists()

    unused = contract.model_copy(update={"imports": ['"fmt"', '"time"']})
    errors = contract_errors([unused], go, tmp_path)
    assert any(
        e.startswith("contract shapes/box.go: line") and "time" in e
        for e in errors
    ), errors

    clash = contract.model_copy(
        update={
            "symbols": [
                *contract.symbols,
                SymbolStub(symbol="Circle", code="type Circle int"),
            ]
        }
    )
    errors = contract_errors([clash], go, tmp_path)
    assert any("Circle redeclared" in e for e in errors), errors


def test_contract_import_errors_are_attributed_to_the_contract(
    go: GoDriver, tmp_path: Path
) -> None:
    from faberflow.contracts import contract_errors

    (tmp_path / "go.mod").write_text("module example.com/m\n\ngo 1.22\n")
    (tmp_path / "shapes").mkdir()
    (tmp_path / "shapes" / "old.go").write_text("package shapes\n")
    missing = _box_contract().model_copy(
        update={"imports": ['"fmt"', '"example.com/m/missing"']}
    )
    errors = contract_errors([missing], go, tmp_path)
    assert any(
        e.startswith("contract shapes/box.go: line") and "missing" in e
        for e in errors
    ), errors


def test_contract_build_failures_outside_the_contracts_are_not_success(
    go: GoDriver, tmp_path: Path
) -> None:
    from faberflow.contracts import contract_errors

    (tmp_path / "go.mod").write_text("module example.com/m\n\ngo 1.22\n")
    (tmp_path / "shapes").mkdir()
    (tmp_path / "shapes" / "bad.go").write_text("package shapes\n\nfunc {\n")
    with pytest.raises(GoToolchainError, match="outside the contracts"):
        contract_errors([_box_contract()], go, tmp_path)


@pytest.mark.parametrize("flag", ["timed_out", "output_limited"])
def test_contract_build_that_did_not_finish_is_an_error(
    go: GoDriver,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    flag: str,
) -> None:
    (tmp_path / "go.mod").write_text("module example.com/m\n\ngo 1.22\n")
    unfinished = ProcessResult(
        returncode=0, stdout="", stderr="", **{flag: True}
    )
    monkeypatch.setattr(go_module, "run_bounded", lambda *a, **k: unfinished)
    with pytest.raises(GoToolchainError, match="did not finish"):
        go.check_modules(tmp_path, {"a.go": "package a\n"})


def test_contract_check_needs_a_module_and_the_toolchain(
    go: GoDriver, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sources = {"a.go": "package a\n"}
    assert go.check_modules(None, sources) == []
    with pytest.raises(GoToolchainError, match=r"go\.mod"):
        go.check_modules(tmp_path, sources)
    monkeypatch.setattr(go_module.shutil, "which", lambda _name: None)
    with pytest.raises(GoToolchainError, match="`go` is required"):
        go.check_modules(tmp_path, sources)


def test_signatures_ignore_bodies_and_struct_growth(go: GoDriver) -> None:
    sigs = go.signatures(SOURCE)
    assert sigs["Box.Grow"] == "func (b *Box) Grow(n int) int"
    assert sigs["Describe"] == "func Describe(b Box) string"
    assert sigs["Box"].endswith("Box struct")
    assert sigs["Small"] == "const Small"
    implemented = SOURCE.replace("return b.Size + n", "return n").replace(
        "Size int", "Size int\n\tcache map[string]int"
    )
    assert go.signatures(implemented) == sigs
    assert go.is_public("Box.Grow") and not go.is_public("box.Grow")


def test_inspect_exports(go: GoDriver) -> None:
    out = go.inspect_exports(SOURCE, "s.go")
    assert "package shapes" in out
    assert "// Grow grows.\nfunc (b *Box) Grow(n int) int" in out
    assert "type Box struct" in out
    assert "return b.Size" not in out
    assert "const Small = 1" in out


def test_replace_keeps_doc_comment(go: GoDriver) -> None:
    out = go.format(
        go.replace_node(
            SOURCE,
            "Grow",
            "func (b *Box) Grow(n int) int {\n\treturn n\n}",
            "Box",
        ),
        "s.go",
    )
    assert (
        "// Grow grows.\nfunc (b *Box) Grow(n int) int {\n\treturn n\n}" in out
    )
    out = go.replace_node(
        SOURCE, "Box.Grow", "func (b *Box) Grow(n int) int { return 0 }", None
    )
    assert "return 0" in out
    with pytest.raises(SymbolNotFoundError):
        go.replace_node(SOURCE, "Missing", "func Missing() {}", None)
    with pytest.raises(ASTParseError):
        go.replace_node(SOURCE, "Describe", "func Describe( {", None)


def test_insert_method_and_function(go: GoDriver) -> None:
    out = go.format(
        go.insert_node(SOURCE, "Box", "func (b *Box) Shrink() {}", "append"),
        "s.go",
    )
    assert (
        out.index("func (b *Box) Grow")
        < out.index("func (b *Box) Shrink")
        < out.index("const (")
    )
    out = go.format(
        go.insert_node(
            SOURCE, None, "func New() Box { return Box{} }", "after:Describe"
        ),
        "s.go",
    )
    assert out.rstrip().endswith("func New() Box { return Box{} }")
    with pytest.raises(DuplicateSymbolError):
        go.insert_node(
            SOURCE, None, 'func Describe(b Box) string { return "" }', "append"
        )


def test_upsert_grouped_and_new(go: GoDriver) -> None:
    out = go.format(
        go.upsert_module_statement(SOURCE, "const", "Large", "const Large = 3"),
        "s.go",
    )
    assert "Large = 3" in out and "Small = 1" in out
    out = go.format(
        go.upsert_module_statement(
            SOURCE, "var", "Default", "var Default = Box{}"
        ),
        "s.go",
    )
    assert (
        out.index('import "fmt"')
        < out.index("var Default")
        < out.index("type Box")
    )
    with pytest.raises(ValueError):
        go.upsert_module_statement(
            SOURCE, "const", "Default", "var Default = 1"
        )


def test_add_import_variants(go: GoDriver) -> None:
    out = go.format(go.add_import(SOURCE, '"strings"'), "s.go")
    assert 'import (\n\t"fmt"\n\t"strings"\n)' in out
    assert go.add_import(SOURCE, "fmt") == SOURCE
    out = go.format(go.add_import(out, 'import str "strings"'), "s.go")
    assert 'str "strings"' in out
    bare = "package x\n"
    assert 'import "os"' in go.add_import(bare, '"os"')


def test_syntax_errors(go: GoDriver) -> None:
    with pytest.raises(ASTParseError, match="line"):
        go.check_syntax("package x\nfunc (", "x.go")


def test_targets_and_tests(go: GoDriver) -> None:
    assert go.test_targets(["pkg/a/a_test.go", "b_test.go", "README.md"]) == [
        ".",
        "./pkg/a",
    ]
    assert go.is_test_file("x_test.go") and not go.is_test_file("x.go")


def test_go_structural_merge_combines_imports_and_funcs(go: GoDriver) -> None:
    base = 'package p\n\nimport "fmt"\n\nfunc A() { fmt.Println() }\n'
    ours = (
        base.replace('import "fmt"', 'import (\n\t"fmt"\n\t"os"\n)')
        + "\nfunc B() { _ = os.Args }\n"
    )
    theirs = (
        base.replace('import "fmt"', 'import (\n\t"fmt"\n\t"strings"\n)')
        + "\nfunc C() { _ = strings.ToLower }\n"
    )
    result = structural_merge(go, "p.go", base, ours, theirs)
    assert result.clean
    formatted = go.format(result.source or "", "p.go")
    for needle in ('"os"', '"strings"', "func B()", "func C()", "func A()"):
        assert needle in formatted


INITS = (
    'package p\n\nfunc init() { println("first") }\n\n'
    'func init() { println("second") }\n'
)


def test_go_merge_keeps_repeated_init_functions(go: GoDriver) -> None:
    ours = INITS + "\nfunc A() {}\n"
    theirs = INITS + "\nfunc B() {}\n"
    result = structural_merge(go, "p.go", INITS, ours, theirs)
    assert result.clean
    source = result.source or ""
    assert source.count('"first"') == 1 and source.count('"second"') == 1
    assert source.index('"first"') < source.index('"second"')


def test_go_merge_conflicts_on_two_sided_init_edits(go: GoDriver) -> None:
    ours = INITS.replace('"first"', '"ours"')
    theirs = INITS.replace('"second"', '"theirs"')
    result = structural_merge(go, "p.go", INITS, ours, theirs)
    assert not result.clean


def test_go_merge_refuses_to_drop_free_comments(go: GoDriver) -> None:
    base = "package p\n\nfunc A() {}\n\n// keep me\n\nfunc B() {}\n"
    ours = base + "\nfunc C() {}\n"
    theirs = base + "\nfunc D() {}\n"
    result = structural_merge(go, "p.go", base, ours, theirs)
    assert not result.clean
    assert "outside units" in result.conflicts[0]
