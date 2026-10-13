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


def test_new_file_header_package_resolution(
    go: GoDriver, tmp_path: Path
) -> None:
    assert (
        go.new_file_header(tmp_path, tmp_path / "main.go") == "package main\n\n"
    )
    (tmp_path / "My-Pkg").mkdir()
    assert (
        go.new_file_header(tmp_path, tmp_path / "My-Pkg" / "x.go")
        == "package mypkg\n\n"
    )
    (tmp_path / "shapes").mkdir()
    (tmp_path / "shapes" / "a.go").write_text("package geometry\n")
    assert (
        go.new_file_header(tmp_path, tmp_path / "shapes" / "b.go")
        == "package geometry\n\n"
    )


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
