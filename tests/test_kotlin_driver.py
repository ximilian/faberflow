from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from faberflow.drivers import (
    ASTParseError,
    DuplicateSymbolError,
    KotlinDriver,
    SymbolNotFoundError,
    detect_language,
)
from faberflow.drivers.kotlin_helper import (
    KotlinToolchainError,
    helper_classpath,
)
from faberflow.merge import structural_merge
from faberflow.policy import is_protected

pytestmark = [
    pytest.mark.kotlin,
    pytest.mark.skipif(shutil.which("java") is None, reason="JDK missing"),
]

SOURCE = """\
// Counters.
package com.x.calc

import com.x.b.Z

/** A counter. */
class Counter(private var n: Int) {
    /** Bump. */
    fun inc(by: Int): Int = TODO()

    private fun hidden() = 1
}

fun top(a: Int): Int {
    return a
}
"""

TESTS = """\
package com.x.calc

import org.junit.jupiter.api.Tag
import org.junit.jupiter.api.Test
import kotlin.test.assertEquals

@Tag("T9-class-level")
class Nested {
    @Test
    fun plain() { assertEquals(1, 1) }
}

class CounterTest {
    @Test
    @Tag("T1-adds-one")
    fun adds() {
        assertEquals("1", Counter(0).inc(1).toString())
    }

    @Test
    fun `T2-adds-two returns two`() {
        assertEquals(2, Counter(0).inc(2))
        assertEquals(3, Counter(0).inc(3))
    }

    fun helper() = 1
}
"""


@pytest.fixture(scope="module")
def kt() -> KotlinDriver:
    try:
        helper_classpath()
    except KotlinToolchainError as exc:
        pytest.skip(f"Kotlin parser helper unavailable: {exc}")
    return KotlinDriver()


def test_detects_kotlin_projects(tmp_path: Path) -> None:
    assert detect_language(tmp_path) == "python"
    (tmp_path / "settings.gradle.kts").write_text("")
    assert detect_language(tmp_path) == "kotlin"


def test_syntax_errors_are_reported(kt: KotlinDriver) -> None:
    kt.check_syntax(SOURCE, "a.kt")
    with pytest.raises(ASTParseError):
        kt.check_syntax("fun broken( {", "a.kt")


def test_inspect_and_signatures_hide_bodies_and_private(
    kt: KotlinDriver,
) -> None:
    exports = kt.inspect_exports(SOURCE, "a.kt")
    assert "fun inc(by: Int): Int" in exports
    assert "TODO()" not in exports
    assert "hidden" not in exports
    assert kt.signatures(SOURCE) == {
        "Counter": "class Counter(private var n: Int)",
        "Counter.inc": "fun inc(by: Int): Int",
        "top": "fun top(a: Int): Int",
    }
    assert kt.has_symbol(SOURCE, "Counter.inc")
    assert not kt.has_symbol(SOURCE, "Counter.dec")


def test_replace_keeps_kdoc_and_indents(kt: KotlinDriver) -> None:
    updated = kt.replace_node(
        SOURCE, "inc", "fun inc(by: Int): Int {\n    return by\n}", "Counter"
    )
    assert (
        "/** Bump. */\n    fun inc(by: Int): Int {\n        return by\n    }"
        in (updated)
    )
    kt.check_syntax(updated, "a.kt")
    with pytest.raises(SymbolNotFoundError):
        kt.replace_node(SOURCE, "nope", "fun nope() = 1", None)


def test_insert_members_and_top_level(kt: KotlinDriver) -> None:
    code = "fun dec(): Int = TODO()"
    appended = kt.insert_node(SOURCE, "Counter", code, "append")
    assert appended.index("fun dec") > appended.index("hidden")
    before = kt.insert_node(SOURCE, "Counter", code, "before:inc")
    assert before.index("fun dec") < before.index("fun inc")
    top = kt.insert_node(SOURCE, None, "fun more(): Int = TODO()", "after:top")
    assert top.rstrip().endswith("fun more(): Int = TODO()")
    for updated in (appended, before, top):
        kt.check_syntax(updated, "a.kt")
    with pytest.raises(DuplicateSymbolError):
        kt.insert_node(SOURCE, "Counter", "fun inc(): Int = TODO()")
    with pytest.raises(SymbolNotFoundError):
        kt.insert_node(SOURCE, "Missing", code)


def test_class_without_body_gets_one(kt: KotlinDriver) -> None:
    updated = kt.insert_node(
        "class Box(val size: Int)\n", "Box", "fun grow(): Int = TODO()"
    )
    kt.check_syntax(updated, "a.kt")
    assert "class Box(val size: Int) {\n    fun grow(): Int = TODO()\n}" in (
        updated
    )


def test_imports_are_sorted_and_deduplicated(kt: KotlinDriver) -> None:
    updated = kt.add_import(SOURCE, "com.x.a.A")
    assert updated.index("com.x.a.A") < updated.index("com.x.b.Z")
    assert kt.add_import(updated, "import com.x.a.A") == updated
    assert "import q.R as S" in kt.add_import(SOURCE, "q.R as S")
    assert "import q.*" in kt.add_import(SOURCE, "q.*")
    with pytest.raises(ValueError, match="import_statement"):
        kt.add_import(SOURCE, "not an import!")


def test_upsert_module_statement(kt: KotlinDriver) -> None:
    updated = kt.upsert_module_statement(
        SOURCE, "const", "LIMIT", "const val LIMIT = 3"
    )
    assert "const val LIMIT = 3" in updated
    again = kt.upsert_module_statement(
        updated, "const", "LIMIT", "const val LIMIT = 4"
    )
    assert "LIMIT = 4" in again
    assert "LIMIT = 3" not in again
    with pytest.raises(ValueError, match="must declare"):
        kt.upsert_module_statement(SOURCE, "const", "X", "const val Y = 1")


def test_stub_rules(kt: KotlinDriver) -> None:
    assert kt.stub_errors("Counter.inc", "fun inc(by: Int): Int = TODO()") == []
    assert kt.stub_errors("top", 'fun top(): Int { TODO("later") }') == []
    assert kt.stub_errors("Repo", "interface Repo { fun get(): String }") == []
    assert kt.stub_errors("Counter.inc", "fun inc(by: Int): Int { return by }")
    assert kt.stub_errors("Counter.inc", "fun inc(by: Int): Int") == []
    with pytest.raises(ValueError, match="needs a body"):
        kt.insert_node("class Counter\n", "Counter", "fun inc(by: Int): Int")
    assert kt.stub_errors("Counter.inc", "fun other(): Int = TODO()")
    assert kt.stub_errors("a", "import x.Y\nfun a(): Int = TODO()")
    assert kt.stub_errors("a", "fun a(): Int = TODO()\nfun b(): Int = TODO()")
    assert kt.stub_errors("a", "fun a(")


def test_bodiless_members_need_an_interface_or_abstract(
    kt: KotlinDriver,
) -> None:
    dao = (
        '@Query("SELECT * FROM plant")\n'
        "suspend fun queryPage(limit: Int): List<String>"
    )
    updated = kt.insert_node("interface PlantDao\n", "PlantDao", dao)
    kt.check_syntax(updated, "PlantDao.kt")
    assert "suspend fun queryPage(limit: Int): List<String>" in updated

    abstract_updated = kt.insert_node(
        "abstract class Base\n", "Base", "abstract fun key(): String"
    )
    kt.check_syntax(abstract_updated, "Base.kt")

    with pytest.raises(ValueError, match=r"Box.grow.*needs a body"):
        kt.insert_node("class Box\n", "Box", "fun grow(): Int")


def test_member_contracts_defer_body_check_to_insertion(
    kt: KotlinDriver,
) -> None:
    dao = '@Query("SELECT * FROM plant") suspend fun queryPage(limit: Int): Int'
    assert kt.stub_errors("PlantDao.queryPage", dao) == []
    assert kt.stub_errors("a", "fun a(): Int")


def test_single_line_getter_is_not_rewritten_into_a_double_getter(
    kt: KotlinDriver,
) -> None:
    getter = "val listState: StateFlow<Int> get() = TODO()"
    assert kt._lazy_stub(getter) == getter
    assert kt._lazy_stub("val a: Int = TODO()") == "val a: Int get() = TODO()"

    updated = kt.insert_stub("class VM\n", "VM.listState", getter)
    kt.check_syntax(updated, "VM.kt")
    assert f"    {getter}" in updated


def test_new_module_derives_the_package(kt: KotlinDriver) -> None:
    rel = "app/src/main/kotlin/com/x/calc/Calc.kt"
    assert kt.new_module(None, rel, "Calc.\nThings.") == (
        "// Calc.\n// Things.\npackage com.x.calc\n\n"
    )
    assert kt.new_module(None, "app/src/main/kotlin/Main.kt", "") == ""


def test_test_files_and_targets(kt: KotlinDriver, tmp_path: Path) -> None:
    assert kt.is_test_file("app/src/test/kotlin/a/B.kt")
    assert kt.is_test_file("app/src/androidTest/kotlin/a/B.kt")
    assert kt.is_test_file("src/main/kotlin/ATest.kt")
    assert not kt.is_test_file("app/src/main/kotlin/a/B.kt")
    files = [
        "core/src/test/kotlin/A.kt",
        "app/src/test/kotlin/B.kt",
        "src/test/kotlin/C.kt",
        "app/src/androidTest/kotlin/D.kt",
        "README.md",
    ]
    assert kt.test_targets(files) == [":app:test", ":core:test", ":test"]
    (tmp_path / "app").mkdir()
    (tmp_path / "app/build.gradle.kts").write_text(
        'plugins { id("com.android.application") }'
    )
    assert kt.test_targets(files, tmp_path) == [
        ":app:testDebugUnitTest",
        ":core:test",
        ":test",
    ]


def test_case_ids_from_tags_and_names(kt: KotlinDriver) -> None:
    units = kt.test_units(TESTS, "CounterTest.kt")
    assert set(units) == {
        "CounterTest.adds",
        "CounterTest.T2-adds-two returns two",
        "Nested.plain",
    }
    assert units["CounterTest.adds"].case_ids == {"T1-adds-one"}
    assert units["CounterTest.T2-adds-two returns two"].case_ids == {
        "T2-adds-two"
    }
    assert units["Nested.plain"].case_ids == {"T9-class-level"}


def test_expected_literal_needs_a_single_direct_assertion(
    kt: KotlinDriver,
) -> None:
    units = kt.test_units(TESTS, "CounterTest.kt")
    single = units["CounterTest.adds"]
    assert kt.asserts_expected(single, "1")
    assert kt.asserts_expected(single, '"1"')
    assert not kt.asserts_expected(single, "2")
    assert not kt.asserts_expected(
        units["CounterTest.T2-adds-two returns two"], "2"
    )


def test_case_test_id_matches_gradle_output(kt: KotlinDriver) -> None:
    assert (
        kt.case_test_id(
            "core/src/test/kotlin/CounterTest.kt", "CounterTest.adds", "T1-x"
        )
        == "CounterTest > adds"
    )
    assert (
        kt.case_test_id("core/src/test/kotlin/A.kt", "A.Inner.t", "T1-x")
        == "A$Inner > t"
    )


def test_structural_merge_of_disjoint_additions(kt: KotlinDriver) -> None:
    base = "package p\n\nimport a.A\n\nfun a(): Int = 1\n"
    ours = base.replace("import a.A", "import a.A\nimport b.B") + (
        "\nfun b(): Int = 2\n"
    )
    theirs = base + "\nfun c(): Int = 3\n"
    result = structural_merge(kt, "m.kt", base, ours, theirs)
    assert not result.conflicts
    assert result.source is not None
    for name in ("import a.A", "import b.B", "fun a", "fun b", "fun c"):
        assert name in result.source
    kt.check_syntax(result.source, "m.kt")


def test_merge_blockers_and_render(kt: KotlinDriver) -> None:
    assert kt.merge_blockers(SOURCE, "a.kt") == []
    stray = SOURCE + "\n// trailing comment\n"
    assert kt.merge_blockers(stray, "a.kt")
    rendered = kt.render_units(kt.units(SOURCE, "a.kt"))
    kt.check_syntax(rendered, "a.kt")
    assert "class Counter" in rendered


def test_protected_build_files() -> None:
    for rel in (
        "build.gradle.kts",
        "app/build.gradle",
        "app/src/main/AndroidManifest.xml",
        "gradle/libs.versions.toml",
        "gradle/wrapper/gradle-wrapper.properties",
        "app/src/androidTest/kotlin/A.kt",
        "gradlew",
    ):
        assert is_protected(rel), rel
    assert not is_protected("app/src/main/kotlin/A.kt")
    assert not is_protected("app/src/test/kotlin/ATest.kt")


def test_property_stubs_become_lazy_getters() -> None:
    kt = KotlinDriver()
    out = kt.insert_stub(
        "object Reg {\n}\n", "Reg.M", "val M: Migration = TODO()"
    )
    assert "val M: Migration get() = TODO()" in out
    assert "= TODO()\n" not in out.replace("get() = TODO()", "")
    var = kt.insert_stub("", "v", "var v: Int = TODO()")
    assert "get() = TODO()" in var
    assert "set(value) = TODO()" in var
    kept = kt.insert_stub("", "c", "const val c: Int = 1")
    assert "const val c: Int = 1" in kept
    cls = kt.insert_stub(
        "",
        "Box",
        "class Box {\n    val size: Int = TODO()\n    fun f(): Int = TODO()\n}",
    )
    assert "val size: Int get() = TODO()" in cls
    assert "fun f(): Int = TODO()" in cls
