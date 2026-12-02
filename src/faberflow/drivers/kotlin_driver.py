"""Kotlin strategy: Kotlin PSI (bundled helper), ktfmt, Gradle/JUnit harness.

Covers plain Kotlin and Android *local* unit tests (JUnit, Robolectric). Tests
that need a device or emulator (`src/androidTest`) are out of scope: they are
treated as protected files and never run.
"""

from __future__ import annotations

import re
import textwrap
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from faberflow.drivers.base import (
    ASTParseError,
    DuplicateSymbolError,
    LanguageDriver,
    SymbolNotFoundError,
    TestUnit,
    Unit,
    mark_repeated,
    parse_position,
    run_formatter,
)
from faberflow.drivers.kotlin_helper import (
    KotlinToolchainError,
    KtDecl,
    KtFile,
    parse_kotlin,
)
from faberflow.drivers.test_profiles import KotlinTestProfile

__all__ = ["KotlinDriver", "KotlinToolchainError"]

_IMPORT_RE = re.compile(
    r"^(?:import\s+)?(?P<path>[A-Za-z_][\w]*(?:\.[A-Za-z_`][\w`]*)*"
    r"(?:\.\*)?)(?:\s+as\s+(?P<alias>[A-Za-z_]\w*))?\s*;?$"
)
_STATEMENT_KINDS: dict[str, str | None] = {
    "const": "property",
    "val": "property",
    "var": "property",
    "constant": "property",
    "variable": "property",
    "property": "property",
    "assignment": "property",
    "type": "typealias",
    "type_alias": "typealias",
    "typealias": "typealias",
    "export": None,
}
_TEST_ANNOTATIONS = frozenset(
    {"Test", "ParameterizedTest", "RepeatedTest", "TestFactory", "TestTemplate"}
)
# A stub body only reports that the code is not written yet.
_NOT_IMPLEMENTED_BODY = re.compile(
    r"(?:TODO\(.*\)|throw\s+NotImplementedError\(.*\))\s*;?", re.DOTALL
)
# A property stub initialised with TODO(): the initializer runs when the
# enclosing file, object or instance is created, not when the property is read.
_TODO_INITIALIZER = re.compile(
    r"\s*=\s*TODO\((?:[^()]|\([^()]*\))*\)\s*;?\s*", re.DOTALL
)
_NAME_CASE = re.compile(r"^(T\d+-[a-z0-9]+(?:-[a-z0-9]+)*)(?![\w-])")
KOTLIN_CASE_RE = re.compile(r"T\d+-[a-z0-9]+(?:-[a-z0-9]+)*")
_LONG_DECL = 300
_TYPE_KINDS = frozenset({"class", "interface", "object", "enum", "companion"})
_BUILD_FILES = ("build.gradle.kts", "build.gradle")
_DEFAULT_FORMATTER = ["ktfmt", "--kotlinlang-style", "-"]
_ANDROID_PLUGIN = re.compile(
    r"com\.android\.|android\s*\{|libs\.plugins\.android"
)


@dataclass(frozen=True)
class _Module:
    """Gradle project a source file belongs to (by directory layout)."""

    parts: tuple[str, ...]

    def task(self, name: str) -> str:
        return ":" + "".join(f"{p}:" for p in self.parts) + name


def _errors_text(errors: list[dict], limit: int = 5) -> str:
    return "; ".join(
        f"line {e['line']}:{e['column']}: {e['message']}"
        for e in errors[:limit]
    )


def _splice(data: bytes, start: int, end: int, text: str) -> str:
    return (data[:start] + text.encode("utf-8") + data[end:]).decode("utf-8")


def _line_indent(data: bytes, offset: int) -> str:
    """Leading whitespace of the line that holds `offset`."""
    line_start = data.rfind(b"\n", 0, offset) + 1
    line = data[line_start:offset].decode("utf-8")
    return line[: len(line) - len(line.lstrip())]


def _indented(code: str, indent: str) -> str:
    """`code` with every line after the first moved under `indent`."""
    lines = textwrap.dedent(code).strip("\n").splitlines()
    return "\n".join(
        [lines[0].lstrip() if lines else ""]
        + [indent + line if line.strip() else "" for line in lines[1:]]
    )


def _source_set(rel: str) -> tuple[tuple[str, ...], str | None]:
    """(module path parts, source set) of a repository-relative path."""
    parts = PurePosixPath(rel).parts
    if "src" in parts:
        index = parts.index("src")
        source_set = parts[index + 1] if index + 1 < len(parts) - 1 else None
        return parts[:index], source_set
    return parts[:-1], None


def _is_android_module(root: Path | None, module: tuple[str, ...]) -> bool:
    if root is None:
        return False
    directory = root.joinpath(*module)
    for name in _BUILD_FILES:
        build = directory / name
        if build.is_file():
            return bool(
                _ANDROID_PLUGIN.search(build.read_text(encoding="utf-8"))
            )
    return False


class KotlinDriver(LanguageDriver):
    name = "kotlin"
    extensions = (".kt", ".kts")
    default_test_target = ("test",)
    test_profile = KotlinTestProfile()
    # Gradle's up-to-date check is input based, so a reused result is real
    # evidence. No daemon: parallel worktrees must not leak JVMs.
    default_test_command = "./gradlew --console=plain --no-daemon {targets}"
    default_sdks = ("uv",)
    default_apt_packages = (
        "openjdk-17-jdk-headless",
        "google-android-cmdline-tools-19.0-installer",
        "google-android-platform-36-installer",
        "google-android-build-tools-36.0.0-installer",
    )
    default_test_timeout = 1800
    marker_files = ("settings.gradle.kts", "settings.gradle")
    gitignore_entries = (".gradle/", "build/", ".kotlin/", "local.properties")

    # ------------------------------------------------------------------ files

    def is_test_file(self, filepath: str) -> bool:
        _, source_set = _source_set(filepath)
        if source_set is not None:
            return (
                source_set.startswith(("test", "androidTest"))
                or source_set.endswith("Test")
                or PurePosixPath(filepath).stem.endswith(("Test", "Tests"))
            )
        return PurePosixPath(filepath).stem.endswith(("Test", "Tests"))

    def _parse(self, source: str, filepath: str) -> KtFile:
        parsed = parse_kotlin(source, filepath)
        if parsed.errors:
            raise ASTParseError(filepath, _errors_text(parsed.errors))
        return parsed

    def _snippet(self, code: str, label: str) -> KtFile:
        parsed = parse_kotlin(f"{code.strip()}\n", label)
        if parsed.errors:
            raise ASTParseError(label, _errors_text(parsed.errors))
        top = [d for d in parsed.decls if not d.parent]
        if not top:
            raise ValueError(f"{label} must contain at least one declaration")
        return parsed

    def check_syntax(self, source: str, filepath: str) -> None:
        self._parse(source, filepath)

    # ------------------------------------------------------------- inspection

    def _render(self, kf: KtFile, decl: KtDecl, indent: str = "") -> str:
        doc = kf.text(decl.start, decl.node_start).strip()
        if decl.kind == "property":
            full = kf.text(decl.node_start, decl.end).strip()
            text = (
                full
                if len(full) <= _LONG_DECL
                else kf.text(decl.node_start, decl.header_end).rstrip()
                + " = /* ...elided */"
            )
        else:
            text = kf.text(decl.node_start, decl.header_end).strip()
        members = [
            d for d in kf.decls if d.parent == decl.qualified and not d.private
        ]
        if members and decl.kind in _TYPE_KINDS:
            inner = "\n".join(
                self._render(kf, m, indent + "    ") for m in members
            )
            text += f" {{\n{inner}\n{indent}}}"
        out = "\n".join(
            [
                *(indent + line.strip() for line in doc.splitlines()),
                indent + text,
            ]
            if doc
            else [indent + text]
        )
        return out

    def inspect_exports(self, source: str, filepath: str) -> str:
        kf = self._parse(source, filepath)
        parts: list[str] = []
        if kf.package:
            parts.append(kf.text(kf.package["start"], kf.package["end"]))
        parts.extend(kf.text(i["start"], i["end"]) for i in kf.imports)
        if len(parts) > 1:
            parts = [parts[0], "\n".join(parts[1:])]
        parts.extend(
            self._render(kf, d)
            for d in kf.decls
            if not d.parent and not d.private
        )
        return "\n\n".join(parts) + "\n"

    def has_symbol(self, source: str, symbol: str) -> bool:
        kf = self._parse(source, "<source>")
        return any(
            d.qualified == symbol or (not d.parent and d.name == symbol)
            for d in kf.decls
        )

    # -------------------------------------------------------------- mutation

    def _find(self, kf: KtFile, name: str, parent: str | None) -> KtDecl:
        if parent is None and "." in name:
            parent, _, name = name.rpartition(".")
        if parent:
            matches = [
                d for d in kf.decls if d.name == name and d.parent == parent
            ]
        else:
            matches = [
                d for d in kf.decls if d.name == name and not d.parent
            ] or [d for d in kf.decls if d.name == name]
        label = f"{parent + '.' if parent else ''}{name}"
        if not matches:
            raise SymbolNotFoundError(f"{label} not found")
        if len({(m.start, m.end) for m in matches}) > 1:
            raise SymbolNotFoundError(
                f"{name!r} is ambiguous (overloads or several parents); "
                "specify parent_class"
            )
        return matches[0]

    def replace_node(
        self, source: str, target: str, new_code: str, parent_class: str | None
    ) -> str:
        kf = self._parse(source, "<source>")
        self._snippet(new_code, "new_code")
        decl = self._find(kf, target, parent_class)
        indent = _line_indent(kf.data, decl.start)
        code = _indented(new_code, indent)
        # Keep the existing KDoc unless the replacement brings its own.
        start = decl.start if code.startswith(("/*", "//")) else decl.node_start
        return _splice(kf.data, start, decl.end, code)

    def insert_node(
        self,
        source: str,
        target_class: str | None,
        new_code: str,
        position: str = "append",
    ) -> str:
        kind, anchor = parse_position(position)
        kf = self._parse(source, "<source>")
        snippet = self._snippet(new_code, "new_code")
        parent = target_class or ""
        existing = {d.qualified for d in kf.decls}
        for decl in snippet.decls:
            if decl.parent:
                continue
            qualified = f"{parent}.{decl.name}" if parent else decl.name
            if qualified in existing:
                raise DuplicateSymbolError(
                    f"{qualified!r} already exists; "
                    "use replace_ast_node instead"
                )
        if target_class:
            return self._insert_member(kf, target_class, new_code, kind, anchor)
        code = new_code.strip()
        if kind == "append":
            text = kf.data.decode("utf-8").rstrip()
            return f"{text}\n\n{code}\n" if text else f"{code}\n"
        if kind == "prepend":
            offset = max([kf.package_end] + [i["end"] for i in kf.imports])
            return _splice(kf.data, offset, offset, f"\n\n{code}\n")
        anchor_decl = self._find(kf, anchor or "", None)
        if kind == "before":
            return _splice(
                kf.data, anchor_decl.start, anchor_decl.start, f"{code}\n\n"
            )
        return _splice(kf.data, anchor_decl.end, anchor_decl.end, f"\n\n{code}")

    def _check_member_bodies(
        self, new_code: str, owner: KtDecl, owner_name: str
    ) -> None:
        """Bodiless members need an interface owner or the abstract modifier."""
        if owner.kind == "interface":
            return
        snippet = self._snippet(new_code, "new_code")
        for decl in snippet.decls:
            if decl.parent or decl.kind != "fun" or decl.body != "none":
                continue
            if decl.abstract:
                continue
            raise ValueError(
                f"{owner_name}.{decl.name}: `{decl.name}` needs a body that "
                "only calls TODO()"
            )

    def _insert_member(
        self,
        kf: KtFile,
        target_class: str,
        new_code: str,
        kind: str,
        anchor: str | None,
    ) -> str:
        cls = next(
            (
                d
                for d in kf.decls
                if d.qualified == target_class and d.kind in _TYPE_KINDS
            ),
            None,
        )
        if cls is None:
            raise SymbolNotFoundError(f"type {target_class!r} not found")
        self._check_member_bodies(new_code, cls, target_class)
        outer = _line_indent(kf.data, cls.start)
        inner = outer + "    "
        code = inner + _indented(new_code, inner)
        if cls.class_open < 0:
            # `class Foo(...)` without a body gets one.
            return _splice(kf.data, cls.end, cls.end, f" {{\n{code}\n{outer}}}")
        if kind in ("before", "after"):
            member = self._find(kf, anchor or "", target_class)
            if kind == "before":
                return _splice(
                    kf.data,
                    member.start,
                    member.start,
                    f"{code.lstrip()}\n\n{inner}",
                )
            return _splice(kf.data, member.end, member.end, f"\n\n{code}")
        if kind == "prepend":
            offset = cls.class_open + 1
            return _splice(kf.data, offset, offset, f"\n{code}\n")
        before = kf.data[: cls.class_close].decode("utf-8").rstrip()
        after = kf.data[cls.class_close :].decode("utf-8")
        gap = "\n" if before.endswith("{") else "\n\n"
        return f"{before}{gap}{code}\n{outer}{after}"

    def upsert_module_statement(
        self,
        source: str,
        statement_type: str,
        variable_name: str,
        statement_code: str,
    ) -> str:
        if statement_type not in _STATEMENT_KINDS:
            raise ValueError(
                f"statement_type must be one of {sorted(_STATEMENT_KINDS)}"
            )
        kf = self._parse(source, "<source>")
        snippet = self._snippet(statement_code, "statement_code")
        declared = [
            d
            for d in snippet.decls
            if not d.parent
            and d.name == variable_name
            and d.kind in ("property", "typealias")
        ]
        if not declared:
            raise ValueError(f"statement_code must declare {variable_name!r}")
        expected = _STATEMENT_KINDS[statement_type]
        if expected and declared[0].kind != expected:
            raise ValueError(
                f"statement_code declares a {declared[0].kind}, "
                f"expected {expected}"
            )
        code = statement_code.strip()
        for decl in kf.decls:
            if (
                decl.name == variable_name
                and not decl.parent
                and decl.kind in ("property", "typealias")
            ):
                return _splice(kf.data, decl.start, decl.end, code)
        offset = max([kf.package_end] + [i["end"] for i in kf.imports])
        return _splice(kf.data, offset, offset, f"\n\n{code}\n")

    def add_import(self, source: str, import_statement: str) -> str:
        match = _IMPORT_RE.match(import_statement.strip())
        if not match:
            raise ValueError(
                "import_statement must look like `a.b.C`, `a.b.*` "
                "or `a.b.C as D`"
            )
        path, alias = match.group("path"), match.group("alias") or ""
        spec = f"import {path}" + (f" as {alias}" if alias else "")
        kf = self._parse(source, "<source>")

        def full(imp: dict) -> str:
            return imp["path"] + (".*" if imp["star"] else "")

        if any(full(i) == path and i["alias"] == alias for i in kf.imports):
            return source
        for imp in kf.imports:
            if full(imp) > path:
                return _splice(kf.data, imp["start"], imp["start"], spec + "\n")
        if kf.imports:
            end = kf.imports[-1]["end"]
            return _splice(kf.data, end, end, "\n" + spec)
        if kf.package:
            end = kf.package["end"]
            return _splice(kf.data, end, end, f"\n\n{spec}\n")
        return f"{spec}\n\n{source}"

    # --------------------------------------------------- interface contracts

    def _package_for(self, root: Path | None, rel: str) -> str:
        parts = PurePosixPath(rel).parts
        if "src" in parts:
            index = parts.index("src")
            if len(parts) > index + 3 and parts[index + 2] in (
                "kotlin",
                "java",
            ):
                return ".".join(parts[index + 3 : -1])
        if root is not None:
            for sibling in sorted((root / rel).parent.glob("*.kt")):
                parsed = parse_kotlin(
                    sibling.read_text(encoding="utf-8"), sibling.name
                )
                if parsed.package:
                    return parsed.package["name"]
        return ""

    def new_module(self, root: Path | None, rel: str, doc: str) -> str:
        comment = "".join(
            f"// {line}".rstrip() + "\n" for line in doc.strip().splitlines()
        )
        package = self._package_for(root, rel)
        header = f"package {package}\n\n" if package else ""
        return f"{comment}{header}"

    def set_exports(self, source: str, names: list[str]) -> str:
        # Kotlin declarations are public by default: nothing to render.
        return source

    def insert_stub(self, source: str, symbol: str, code: str) -> str:
        return super().insert_stub(source, symbol, self._lazy_stub(code))

    def _lazy_stub(self, code: str) -> str:
        """Turn `val x: T = TODO()` stubs into getters that throw when read.

        An eager initializer throws while the enclosing object, file class or
        instance initialises, so one unimplemented property would take down
        every existing user of that type (`ExceptionInInitializerError`)
        instead of failing only the tests that read it.
        """
        kf = parse_kotlin(f"{code.strip()}\n", "stub.kt")
        if kf.errors:
            return code
        text = kf.data
        # Back to front, so earlier offsets stay valid while splicing.
        for decl in sorted(kf.decls, key=lambda d: d.start, reverse=True):
            if decl.kind != "property":
                continue
            header = kf.text(decl.node_start, decl.end)
            match = _TODO_INITIALIZER.search(header)
            if not match or match.end() != len(header):
                continue
            head = header[: match.start()]
            if re.search(r"\b(?:const|lateinit)\b", head):
                continue
            # An explicit getter already exists; a second one breaks the stub.
            if re.search(r"\bget\s*\(", head):
                continue
            accessors = " get() = TODO()"
            if re.search(r"\bvar\b", head):
                accessors += "\n    set(value) = TODO()"
            text = (
                text[: decl.node_start]
                + (head + accessors).encode("utf-8")
                + text[decl.end :]
            )
        return text.decode("utf-8").strip()

    def stub_errors(self, symbol: str, code: str) -> list[str]:
        snippet = parse_kotlin(f"{code.strip()}\n", "stub.kt")
        if snippet.errors:
            return [f"invalid syntax: {_errors_text(snippet.errors)}"]
        if snippet.imports or snippet.package:
            return ["package and imports belong in the contract, not in `code`"]
        top = [d for d in snippet.decls if not d.parent]
        if len(top) != 1:
            return ["`code` must hold exactly one declaration"]
        name = symbol.rpartition(".")[2]
        if top[0].name != name:
            return [f"`code` must declare {symbol}"]
        kinds = {d.qualified: d.kind for d in snippet.decls}
        for decl in snippet.decls:
            if decl.kind != "fun":
                continue
            if decl.body == "none":
                if not decl.parent and "." in symbol:
                    # The owner is in the target file, not this snippet, so
                    # only insertion can tell an interface apart.
                    continue
                owner = kinds.get(decl.parent, "")
                if owner != "interface" and not decl.abstract:
                    return [
                        f"{symbol}: `{decl.qualified}` needs a body that "
                        "only calls TODO()"
                    ]
                continue
            if not _NOT_IMPLEMENTED_BODY.fullmatch(decl.body_text.strip()):
                return [
                    f"{symbol}: `{decl.qualified}` body must only call TODO()"
                ]
        return []

    # ------------------------------------------------- interface preservation

    def signatures(self, source: str) -> dict[str, str]:
        kf = self._parse(source, "<source>")
        sigs: dict[str, str] = {}
        for decl in kf.decls:
            if decl.private:
                continue
            header = " ".join(kf.text(decl.node_start, decl.header_end).split())
            key = decl.qualified
            index = 2
            while key in sigs:
                key = f"{decl.qualified}#{index}"
                index += 1
            sigs[key] = header
        return sigs

    def is_public(self, key: str) -> bool:
        # `signatures` already leaves private declarations out.
        return True

    # ----------------------------------------------------- structural merge

    def units(self, source: str, filepath: str) -> list[Unit]:
        kf = self._parse(source, filepath)
        units = [Unit("package", kf.text(0, kf.package_end))]
        for imp in kf.imports:
            alias = f" as {imp['alias']}" if imp["alias"] else ""
            path = imp["path"] + (".*" if imp["star"] else "")
            units.append(
                Unit(f"import:{path}{alias}", kf.text(imp["start"], imp["end"]))
            )
        decls = [
            Unit(f"{d.kind}:{d.name}", kf.text(d.start, d.end))
            for d in kf.decls
            if not d.parent
        ]
        return mark_repeated(units) + mark_repeated(decls)

    def merge_blockers(self, source: str, filepath: str) -> list[str]:
        """Text outside package/imports/declarations would be dropped."""
        kf = self._parse(source, filepath)
        covered = [(0, kf.package_end)]
        covered += [(i["start"], i["end"]) for i in kf.imports]
        covered += [(d.start, d.end) for d in kf.decls if not d.parent]
        covered.sort()
        leftover, cursor = bytearray(), 0
        for start, end in covered:
            if start > cursor:
                leftover += kf.data[cursor:start]
            cursor = max(cursor, end)
        leftover += kf.data[cursor:]
        if leftover.decode("utf-8").strip():
            return [f"<{filepath} has comments or directives outside units>"]
        return []

    def render_units(self, units: list[Unit]) -> str:
        package = next((u.code for u in units if u.key == "package"), "")
        imports = [u.code.strip() for u in units if u.key.startswith("import:")]
        decls = [
            u.code.strip()
            for u in units
            if u.key != "package" and not u.key.startswith("import:")
        ]
        parts = [package.rstrip()] if package.strip() else []
        if imports:
            parts.append("\n".join(imports))
        parts.extend(decls)
        return "\n\n".join(parts) + "\n"

    # ---------------------------------------------------------------- tooling

    def format(
        self, source: str, filepath: str, cwd: Path | None = None
    ) -> str:
        return run_formatter(
            self.formatter_override or list(_DEFAULT_FORMATTER), source, cwd
        )

    def _task(self, rel: str, root: Path | None) -> str | None:
        module, source_set = _source_set(rel)
        if source_set is not None and source_set.startswith("androidTest"):
            return None
        android = _is_android_module(root, module)
        # `test` is a lifecycle task in Android modules (both variants).
        name = "testDebugUnitTest" if android else "test"
        return _Module(module).task(name)

    def test_targets(
        self, files: list[str], root: Path | None = None
    ) -> list[str]:
        tasks = {
            task
            for f in files
            if f.endswith(".kt") and self.is_test_file(f)
            if (task := self._task(f, root)) is not None
        }
        return sorted(tasks)

    # ------------------------------------------------- planned test cases

    def _tests(self, kf: KtFile) -> dict[str, tuple[KtDecl, frozenset[str]]]:
        by_name = {d.qualified: d for d in kf.decls}
        tests: dict[str, tuple[KtDecl, frozenset[str]]] = {}
        for decl in kf.decls:
            names = {a["name"] for a in decl.annotations}
            if decl.kind != "fun" or not names & _TEST_ANNOTATIONS:
                continue
            cases = set(_tag_ids(decl))
            match = _NAME_CASE.match(decl.name)
            if match:
                cases.add(match.group(1))
            owner = by_name.get(decl.parent)
            while owner is not None:
                cases.update(_tag_ids(owner))
                owner = by_name.get(owner.parent)
            tests[decl.qualified] = (
                decl,
                frozenset(c for c in cases if KOTLIN_CASE_RE.fullmatch(c)),
            )
        return tests

    def test_units(self, source: str, filepath: str) -> dict[str, TestUnit]:
        kf = self._parse(source, filepath)
        return {
            name: TestUnit(
                kf.text(decl.start, decl.end),
                cases,
                expected_literal=decl.expected or "",
            )
            for name, (decl, cases) in self._tests(kf).items()
        }

    def case_test_id(
        self,
        filepath: str,
        name: str,
        case_id: str,
    ) -> str:
        *classes, method = name.split(".")
        owner = "$".join(classes)
        return f"{owner} > {method}"

    def asserts_expected(self, unit: TestUnit, expected: str) -> bool:
        planned = expected.strip()
        if len(planned) >= 2 and planned[0] == planned[-1] == '"':
            planned = planned[1:-1]
        return bool(unit.expected_literal and unit.expected_literal == planned)


def _tag_ids(decl: KtDecl) -> list[str]:
    return [
        arg
        for annotation in decl.annotations
        if annotation["name"] == "Tag"
        for arg in annotation["args"][:1]
        if arg
    ]
