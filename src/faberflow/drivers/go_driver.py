"""Go strategy: go/ast (bundled helper), gofmt formatter, go test harness."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path, PurePosixPath
from typing import Any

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
from faberflow.drivers.test_profiles import GoTestProfile
from faberflow.execution import run_bounded

_BUILD_LOCK = threading.Lock()
_IMPORT_RE = re.compile(
    r'^(?:import\s+)?(?:(?P<name>[A-Za-z_][A-Za-z0-9_]*|\.)\s+)?"?(?P<path>[^"\s]+)"?$'
)
_STATEMENT_KINDS = {
    "const": "const",
    "var": "var",
    "type": "type",
    "constant": "const",
    "variable": "var",
    "type_alias": "type",
    "export": None,
    "assignment": "var",
}
_LONG_DECL = 300
_PANIC_BODY = re.compile(r"\{\s*panic\([^\n;]*\)\s*\}")
_GO_ERROR = re.compile(
    r"^(?P<file>[^\s:][^:]*\.go):(?P<line>\d+):\d+: (?P<message>.+)$"
)
_CHECK_TIMEOUT_SECONDS = 300


class GoToolchainError(RuntimeError):
    pass


@dataclass
class GoDecl:
    kind: str
    name: str
    recv: str
    start: int
    end: int
    node_start: int
    header_end: int
    grouped: bool
    group_start: int
    group_end: int
    exported: bool
    case_ids: list[str] = field(default_factory=list)
    expected: str = ""

    @property
    def qualified(self) -> str:
        return f"{self.recv}.{self.name}" if self.recv else self.name


@dataclass
class GoFile:
    data: bytes
    package: str
    package_start: int
    package_end: int
    imports: list[dict[str, Any]] = field(default_factory=list)
    import_decls: list[dict[str, Any]] = field(default_factory=list)
    decls: list[GoDecl] = field(default_factory=list)
    errors: list[dict[str, Any]] = field(default_factory=list)

    def text(self, start: int, end: int) -> str:
        return self.data[start:end].decode("utf-8")


def _cache_dir() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "faberflow"


def helper_binary() -> Path:
    """Build (once per helper source revision) and return the go/ast helper."""
    source_dir = resources.files("faberflow.drivers") / "goast"
    main_go = (source_dir / "main.go").read_bytes()
    go_mod = (source_dir / "go.mod").read_bytes()
    digest = hashlib.sha256(main_go + go_mod).hexdigest()[:16]
    target = _cache_dir() / f"faberflow-goast-{digest}"
    if target.is_file():
        return target
    go = shutil.which("go")
    if go is None:
        raise GoToolchainError(
            "the Go toolchain (`go`) is required for the Go language driver"
        )
    with _BUILD_LOCK:
        if target.is_file():
            return target
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "main.go").write_bytes(main_go)
            Path(tmp, "go.mod").write_bytes(go_mod)
            out = target.with_name(f"{target.name}.{os.getpid()}.tmp")
            env = {
                **os.environ,
                "CGO_ENABLED": "0",
                "GOWORK": "off",
                "GOFLAGS": "-mod=mod",
            }
            proc = subprocess.run(
                [go, "build", "-o", str(out), "."],
                cwd=tmp,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                raise GoToolchainError(
                    f"failed to build go/ast helper: {proc.stderr.strip()}"
                )
            os.replace(out, target)
    return target


def parse_go(source: str, filepath: str = "input.go") -> GoFile:
    proc = subprocess.run(
        [str(helper_binary()), filepath],
        input=source.encode("utf-8"),
        capture_output=True,
        check=False,
        timeout=60,
    )
    if proc.returncode != 0:
        stderr = proc.stderr.decode(errors="replace").strip()
        raise GoToolchainError(f"go/ast helper failed: {stderr}")
    raw = json.loads(proc.stdout)
    return GoFile(
        data=source.encode("utf-8"),
        package=raw["package"],
        package_start=raw["package_start"],
        package_end=raw["package_end"],
        imports=raw["imports"],
        import_decls=raw["import_decls"],
        decls=[GoDecl(**d) for d in raw["decls"]],
        errors=raw["errors"],
    )


def _errors_text(errors: list[dict[str, Any]], limit: int = 5) -> str:
    return "; ".join(
        f"line {e['line']}:{e['column']}: {e['message']}"
        for e in errors[:limit]
    )


def _splice(data: bytes, start: int, end: int, text: str) -> str:
    return (data[:start] + text.encode("utf-8") + data[end:]).decode("utf-8")


def _strip_keyword(code: str, keyword: str) -> str:
    stripped = code.strip()
    return (
        stripped[len(keyword) :].lstrip()
        if stripped.startswith(keyword + " ")
        else stripped
    )


def _module_root(root: Path, rel: str) -> Path | None:
    """Nearest directory holding `go.mod` between `rel` and `root`."""
    for directory in (root / rel).parents:
        if (directory / "go.mod").is_file():
            return directory
        if directory == root:
            return None
    return None


def _build_errors(
    go: str,
    module: Path,
    overlay: Path,
    target: str,
    owners: dict[Path, str],
    tmp: str,
) -> list[str]:
    proc = run_bounded(
        [go, "build", "-overlay", str(overlay), "-o", f"{tmp}/out", target],
        module,
        timeout=_CHECK_TIMEOUT_SECONDS,
    )
    if proc.timed_out or proc.output_limited:
        raise GoToolchainError(
            f"`go build {target}` in {module} did not finish: "
            + ("timed out" if proc.timed_out else "output limit reached")
        )
    if proc.returncode == 0:
        return []
    errors: list[str] = []
    # Indented lines detail the error above them (e.g. "other declaration").
    current = ""
    for line in proc.output.splitlines():
        match = _GO_ERROR.match(line.strip())
        if match is None:
            continue
        if not line[:1].isspace():
            current = match["message"]
        rel = owners.get((module / match["file"]).resolve())
        if rel is not None and current:
            errors.append(f"contract {rel}: line {match['line']}: {current}")
    if not errors:
        # No diagnostic blames a contract file: repository or toolchain fault.
        raise GoToolchainError(
            f"`go build {target}` in {module} failed outside the contracts:\n"
            f"{proc.output.strip()}"
        )
    return errors


class GoDriver(LanguageDriver):
    name = "go"
    extensions = (".go",)
    default_test_target = ("./...",)
    test_profile = GoTestProfile()
    # -count=1: cached results are not evidence that the code was re-tested.
    default_test_command = "go test -count=1 {targets}"
    default_sdks = ("go", "uv")
    marker_files = ("go.mod",)

    def is_test_file(self, filepath: str) -> bool:
        return filepath.endswith("_test.go")

    def _package_for(self, root: Path, target: Path) -> str:
        for sibling in sorted(target.parent.glob("*.go")):
            if sibling.name.endswith("_test.go"):
                continue
            parsed = parse_go(sibling.read_text(encoding="utf-8"), sibling.name)
            if parsed.package:
                return parsed.package
        if target.parent.resolve() == root.resolve():
            return "main"
        return re.sub(r"[^a-z0-9_]", "", target.parent.name.lower()) or "main"

    def _parse(self, source: str, filepath: str) -> GoFile:
        parsed = parse_go(source, filepath)
        if parsed.errors:
            raise ASTParseError(filepath, _errors_text(parsed.errors))
        return parsed

    def _parse_snippet(self, code: str, label: str) -> GoFile:
        parsed = parse_go(f"package snippet\n\n{code.strip()}\n", label)
        if parsed.errors:
            raise ASTParseError(label, _errors_text(parsed.errors))
        if not parsed.decls:
            raise ValueError(f"{label} must contain at least one declaration")
        return parsed

    def check_syntax(self, source: str, filepath: str) -> None:
        self._parse(source, filepath)

    # ------------------------------------------------------------- inspection

    def inspect_exports(self, source: str, filepath: str) -> str:
        gf = self._parse(source, filepath)
        parts = [gf.text(gf.package_start, gf.package_end)]
        parts.extend(gf.text(d["start"], d["end"]) for d in gf.import_decls)
        seen: set[tuple[int, int]] = set()
        for decl in gf.decls:
            if (decl.start, decl.end) in seen:
                continue
            seen.add((decl.start, decl.end))
            if decl.kind in ("func", "method"):
                doc = gf.text(decl.start, decl.node_start)
                parts.append(
                    doc + gf.text(decl.node_start, decl.header_end).rstrip()
                )
                continue
            text = gf.text(decl.start, decl.end)
            if decl.kind != "type" and len(text) > _LONG_DECL:
                text = text[:_LONG_DECL] + " /* ...elided */"
            parts.append(f"{decl.kind} {text}" if decl.grouped else text)
        return "\n\n".join(parts) + "\n"

    def has_symbol(self, source: str, symbol: str) -> bool:
        gf = self._parse(source, "<source>")
        return any(
            d.qualified == symbol or (not d.recv and d.name == symbol)
            for d in gf.decls
        )

    # -------------------------------------------------------------- mutation

    def _find(self, gf: GoFile, name: str, recv: str | None) -> GoDecl:
        if recv is None and "." in name:
            recv, name = name.split(".", 1)
        if recv:
            matches = [d for d in gf.decls if d.name == name and d.recv == recv]
        else:
            matches = [
                d for d in gf.decls if d.name == name and not d.recv
            ] or [d for d in gf.decls if d.name == name]
        if not matches:
            raise SymbolNotFoundError(
                f"{recv + '.' if recv else ''}{name} not found"
            )
        if len({(m.start, m.end) for m in matches}) > 1:
            raise SymbolNotFoundError(
                f"{name!r} is ambiguous; specify parent_class (receiver type)"
            )
        return matches[0]

    def replace_node(
        self, source: str, target: str, new_code: str, parent_class: str | None
    ) -> str:
        gf = self._parse(source, "<source>")
        snippet = self._parse_snippet(new_code, "new_code")
        decl = self._find(gf, target, parent_class)
        code = new_code.strip()
        if decl.grouped:
            code = _strip_keyword(code, snippet.decls[0].kind)
        # Keep the existing doc comment unless the replacement brings its own.
        start = decl.start if code.startswith(("//", "/*")) else decl.node_start
        return _splice(gf.data, start, decl.end, code)

    def insert_node(
        self,
        source: str,
        target_class: str | None,
        new_code: str,
        position: str = "append",
    ) -> str:
        kind, anchor = parse_position(position)
        gf = self._parse(source, "<source>")
        snippet = self._parse_snippet(new_code, "new_code")
        existing = {d.qualified for d in gf.decls}
        for decl in snippet.decls:
            if decl.qualified in existing:
                raise DuplicateSymbolError(
                    f"{decl.qualified!r} already exists; "
                    "use replace_ast_node instead"
                )
        code = new_code.strip()

        if target_class:
            type_decl = next(
                (
                    d
                    for d in gf.decls
                    if d.kind == "type" and d.name == target_class
                ),
                None,
            )
            if type_decl is None:
                raise SymbolNotFoundError(f"type {target_class!r} not found")
            methods = [d for d in gf.decls if d.recv == target_class]
            if kind == "append":
                offset = max(
                    [
                        type_decl.group_end
                        if type_decl.grouped
                        else type_decl.end
                    ]
                    + [m.end for m in methods]
                )
            elif kind == "prepend":
                offset = (
                    type_decl.group_end if type_decl.grouped else type_decl.end
                )
            else:
                anchor_decl = self._find(gf, anchor or "", target_class)
                offset = (
                    anchor_decl.start if kind == "before" else anchor_decl.end
                )
        elif kind == "append":
            offset = len(gf.data)
        elif kind == "prepend":
            offset = max([gf.package_end] + [d["end"] for d in gf.import_decls])
        else:
            anchor_decl = self._find(gf, anchor or "", None)
            offset = (
                (
                    anchor_decl.group_start
                    if anchor_decl.grouped
                    else anchor_decl.start
                )
                if kind == "before"
                else (
                    anchor_decl.group_end
                    if anchor_decl.grouped
                    else anchor_decl.end
                )
            )

        text = f"{code}\n\n" if kind == "before" else f"\n\n{code}\n"
        return _splice(gf.data, offset, offset, text)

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
        gf = self._parse(source, "<source>")
        snippet = self._parse_snippet(statement_code, "statement_code")
        declared = [
            d
            for d in snippet.decls
            if d.name == variable_name and d.kind in ("var", "const", "type")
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
        for decl in gf.decls:
            if (
                decl.name == variable_name
                and not decl.recv
                and decl.kind in ("var", "const", "type")
            ):
                replacement = (
                    _strip_keyword(code, declared[0].kind)
                    if decl.grouped
                    else code
                )
                return _splice(gf.data, decl.start, decl.end, replacement)
        offset = max([gf.package_end] + [d["end"] for d in gf.import_decls])
        return _splice(gf.data, offset, offset, f"\n\n{code}\n")

    def add_import(self, source: str, import_statement: str) -> str:
        match = _IMPORT_RE.match(import_statement.strip())
        if not match:
            raise ValueError(
                'import_statement must look like `"pkg/path"` '
                'or `alias "pkg/path"`'
            )
        name, path = match.group("name") or "", match.group("path")
        spec = f'{name + " " if name else ""}"{path}"'
        gf = self._parse(source, "<source>")
        if any(i["path"] == path and i["name"] == name for i in gf.imports):
            return source
        grouped = next((d for d in gf.import_decls if d["lparen"] >= 0), None)
        if grouped is not None:
            return _splice(
                gf.data, grouped["rparen"], grouped["rparen"], f"\t{spec}\n"
            )
        if gf.import_decls:
            single = gf.import_decls[0]
            old = next(
                i
                for i in gf.imports
                if single["start"] <= i["start"] < single["end"]
            )
            block = (
                f"import (\n\t{gf.text(old['start'], old['end'])}\n\t{spec}\n)"
            )
            return _splice(gf.data, single["start"], single["end"], block)
        return _splice(
            gf.data, gf.package_end, gf.package_end, f"\n\nimport {spec}\n"
        )

    # --------------------------------------------------- interface contracts

    def new_module(self, root: Path | None, rel: str, doc: str) -> str:
        package = (
            self._package_for(root, root / rel) if root is not None else "stub"
        )
        comment = "".join(
            f"// {line}".rstrip() + "\n" for line in doc.strip().splitlines()
        )
        return f"{comment}package {package}\n\n"

    def set_exports(self, source: str, names: list[str]) -> str:
        # Go exports by capitalisation, so there is nothing to render.
        unexported = [n for n in names if not n[:1].isupper()]
        if unexported:
            raise ValueError(
                f"Go exports must be capitalised identifiers: {unexported}"
            )
        return source

    def check_modules(
        self, root: Path | None, sources: dict[str, str]
    ) -> list[str]:
        """Compile the stubbed packages through `go build -overlay`.

        The overlay keeps the repository untouched. Only errors located in
        the stubbed files are contract errors; any other failure raises
        GoToolchainError. `root=None` skips compilation (static checks only).
        """
        if root is None or not sources:
            return []
        go = shutil.which("go")
        if go is None:
            raise GoToolchainError("`go` is required to check Go contracts")
        root = root.resolve()
        errors: list[str] = []
        with tempfile.TemporaryDirectory() as tmp:
            replace: dict[str, str] = {}
            owners: dict[Path, str] = {}
            packages: dict[Path, set[str]] = {}
            for index, (rel, source) in enumerate(sorted(sources.items())):
                module = _module_root(root, rel)
                if module is None:
                    raise GoToolchainError(
                        f"no go.mod found for {rel}; Go contracts need a module"
                    )
                copy = Path(tmp, f"{index}_{PurePosixPath(rel).name}")
                copy.write_text(source, encoding="utf-8")
                replace[str(root / rel)] = str(copy)
                # go reports the original path or the overlay copy.
                owners[copy.resolve()] = rel
                owners[(root / rel).resolve()] = rel
                package = (root / rel).parent.relative_to(module).as_posix()
                packages.setdefault(module, set()).add(f"./{package}")
            overlay = Path(tmp, "overlay.json")
            overlay.write_text(json.dumps({"Replace": replace}))
            for module, targets in sorted(packages.items()):
                for target in sorted(targets):
                    errors.extend(
                        _build_errors(go, module, overlay, target, owners, tmp)
                    )
        return list(dict.fromkeys(errors))

    def stub_errors(self, symbol: str, code: str) -> list[str]:
        snippet = parse_go(f"package snippet\n\n{code.strip()}\n", "stub")
        if snippet.errors:
            return [f"invalid syntax: {_errors_text(snippet.errors)}"]
        if snippet.imports:
            return ["imports belong in the contract's `imports`, not `code`"]
        if len(self._spans(snippet)) != 1:
            return ["`code` must hold exactly one declaration"]
        parent, _, name = symbol.rpartition(".")
        decl = next(
            (d for d in snippet.decls if d.name == name and d.recv == parent),
            None,
        )
        if decl is None:
            return [f"`code` must declare {symbol}"]
        if decl.kind in ("func", "method") and not _PANIC_BODY.fullmatch(
            snippet.text(decl.header_end, decl.end).strip()
        ):
            return [f'{symbol}: body must only call panic("not implemented")']
        return []

    def insert_stub(self, source: str, symbol: str, code: str) -> str:
        parent, _, _ = symbol.rpartition(".")
        gf = self._parse(source, "<source>")
        # A method may live in a different file of the package than its type.
        local = any(d.kind == "type" and d.name == parent for d in gf.decls)
        return self.insert_node(
            source, parent if parent and local else None, code, "append"
        )

    # ------------------------------------------------- interface preservation

    def signatures(self, source: str) -> dict[str, str]:
        gf = self._parse(source, "<source>")
        sigs: dict[str, str] = {}
        for decl in gf.decls:
            if decl.kind in ("func", "method"):
                header = gf.text(decl.node_start, decl.header_end)
            elif decl.kind == "type":
                text = gf.text(decl.node_start, decl.end)
                head = text.split("{", 1)[0].strip()
                # Struct fields may grow; other types are the interface itself.
                header = head if head.endswith("struct") else text
            else:
                header = f"{decl.kind} {decl.name}"
            sigs[decl.qualified] = " ".join(header.split())
        return sigs

    def is_public(self, key: str) -> bool:
        return all(part[:1].isupper() for part in key.split("."))

    # ----------------------------------------------------- structural merge

    @staticmethod
    def _spans(gf: GoFile) -> list[tuple[int, int]]:
        spans: set[tuple[int, int]] = set()
        for decl in gf.decls:
            spans.add(
                (decl.group_start, decl.group_end)
                if decl.grouped
                else (decl.start, decl.end)
            )
        return sorted(spans)

    def units(self, source: str, filepath: str) -> list[Unit]:
        gf = self._parse(source, filepath)
        units = [Unit("package", gf.text(0, gf.package_end))]
        for imp in gf.imports:
            units.append(
                Unit(
                    f"import:{imp['name']} {imp['path']}",
                    gf.text(imp["start"], imp["end"]),
                )
            )
        decls: list[Unit] = []
        for start, end in self._spans(gf):
            decl = next(
                d
                for d in gf.decls
                if (d.group_start if d.grouped else d.start) == start
            )
            key = (
                f"group:{decl.kind}:{decl.name}"
                if decl.grouped
                else f"{decl.kind}:{decl.qualified}"
            )
            decls.append(Unit(key, gf.text(start, end)))
        return mark_repeated(units) + mark_repeated(decls)

    def merge_blockers(self, source: str, filepath: str) -> list[str]:
        """Text outside package/import specs/declarations would be dropped."""
        gf = self._parse(source, filepath)
        covered = [(0, gf.package_end)]
        covered += [(i["start"], i["end"]) for i in gf.imports]
        covered += self._spans(gf)
        covered.sort()
        leftover, cursor = bytearray(), 0
        for start, end in covered:
            if start > cursor:
                leftover += gf.data[cursor:start]
            cursor = max(cursor, end)
        leftover += gf.data[cursor:]
        residue = leftover.decode("utf-8")
        for token in ("import", "(", ")"):
            residue = residue.replace(token, "")
        if residue.strip():
            return [f"<{filepath} has comments or directives outside units>"]
        return []

    def render_units(self, units: list[Unit]) -> str:
        package = next(
            (u.code for u in units if u.key == "package"), "package main"
        )
        imports = [u.code.strip() for u in units if u.key.startswith("import:")]
        decls = [
            u.code.strip()
            for u in units
            if u.key != "package" and not u.key.startswith("import:")
        ]
        parts = [package.rstrip()]
        if imports:
            parts.append(
                "import (\n" + "\n".join(f"\t{i}" for i in imports) + "\n)"
            )
        parts.extend(decls)
        return "\n\n".join(parts) + "\n"

    # ---------------------------------------------------------------- tooling

    def format(
        self, source: str, filepath: str, cwd: Path | None = None
    ) -> str:
        return run_formatter(self.formatter_override or ["gofmt"], source, cwd)

    def test_targets(
        self, files: list[str], root: Path | None = None
    ) -> list[str]:
        targets = set()
        for f in files:
            if f.endswith(".go"):
                parent = PurePosixPath(f).parent.as_posix()
                targets.add("." if parent == "." else f"./{parent}")
        return sorted(targets)

    def test_repair_violations(
        self, before_source: str, after_source: str, filepath: str
    ) -> list[str]:
        self.check_syntax(after_source, filepath)
        before_gf = self._parse(before_source, filepath)
        after_gf = self._parse(after_source, filepath)
        before_funcs = {
            d.name: before_gf.text(d.header_end, d.end)
            for d in before_gf.decls
            if d.kind == "func" and d.name.startswith("Test")
        }
        after_funcs = {
            d.name: after_gf.text(d.header_end, d.end)
            for d in after_gf.decls
            if d.kind == "func" and d.name.startswith("Test")
        }
        violations: list[str] = []
        removed = sorted(set(before_funcs) - set(after_funcs))
        if removed:
            violations.append(
                f"{filepath}: removed or renamed test function(s): "
                + ", ".join(removed)
            )
        skip_re = re.compile(r"\b\w+\.Skip(?:Now|f)?\s*\(")
        for name, body in sorted(after_funcs.items()):
            prev_body = before_funcs.get(name, "")
            if skip_re.search(body) and not skip_re.search(prev_body):
                violations.append(f"{filepath}: {name} added t.Skip")
            inner = body.strip().removeprefix("{").removesuffix("}").strip()
            if prev_body.strip() and not inner:
                violations.append(f"{filepath}: {name} has an empty body")
        return violations

    def test_units(self, source: str, filepath: str) -> dict[str, TestUnit]:
        gf = self._parse(source, filepath)
        units: dict[str, TestUnit] = {}
        for decl in gf.decls:
            if decl.kind != "func" or decl.recv:
                continue
            if not decl.name.startswith("Test"):
                continue
            code = gf.text(decl.start, decl.end)
            units[decl.name] = TestUnit(
                code,
                frozenset(c for c in decl.case_ids if GO_CASE_RE.fullmatch(c)),
                decl.start,
                decl.end,
                expected_literal=decl.expected,
            )
        return units

    def case_control(
        self,
        filepath: str,
        name: str,
        case_id: str,
        root: Path | None = None,
    ) -> tuple[list[str], str]:
        return [
            *self.test_targets([filepath]),
            f"-run=^{re.escape(name)}$/^{re.escape(case_id)}$",
        ], f"{name}/{case_id}"

    def asserts_expected(self, unit: TestUnit, expected: str) -> bool:
        return bool(unit.expected_literal and unit.expected_literal == expected)


GO_CASE_RE = re.compile(r"T\d+-[a-z0-9]+(?:-[a-z0-9]+)*")
