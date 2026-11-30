"""Python strategy: LibCST engine, ruff formatter, pytest harness."""

from __future__ import annotations

import ast
import builtins
import hashlib
import re
import textwrap
import tomllib
from collections.abc import Sequence
from pathlib import Path, PurePosixPath

import libcst as cst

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
from faberflow.drivers.test_profiles import PythonTestProfile

_STATEMENT_TYPES = {
    "constant",
    "variable",
    "assignment",
    "type_alias",
    "export",
}
_LONG_STATEMENT = 400
_BUILTINS = frozenset(dir(builtins)) | {
    "__all__",
    "__annotations__",
    "__doc__",
    "__file__",
    "__name__",
    "__package__",
    "__spec__",
}


def _type_param_names(params: Sequence[ast.type_param]) -> set[str]:
    return {
        p.name
        for p in params
        if isinstance(p, (ast.TypeVar, ast.ParamSpec, ast.TypeVarTuple))
    }


def _target_names(target: ast.AST) -> set[str]:
    return {
        node.id
        for node in ast.walk(target)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
    }


def _scope_bindings(stmts: Sequence[ast.stmt]) -> tuple[set[str], bool]:
    names: set[str] = set()
    star = False
    for stmt in stmts:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            for alias in stmt.names:
                if alias.name == "*":
                    star = True
                else:
                    names.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(
            stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ):
            names.add(stmt.name)
        elif isinstance(stmt, ast.TypeAlias):
            names.add(stmt.name.id)
        elif isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                names.update(_target_names(target))
        elif isinstance(stmt, ast.AnnAssign):
            # Bare `field: T` only sets `__annotations__`, not a runtime name.
            if stmt.value is not None:
                names.update(_target_names(stmt.target))
        elif isinstance(
            stmt, (ast.If, ast.Try, ast.TryStar, ast.With, ast.AsyncWith)
        ):
            blocks: list[list[ast.stmt]] = [stmt.body]
            if isinstance(stmt, ast.If):
                blocks.append(stmt.orelse)
            elif isinstance(stmt, (ast.Try, ast.TryStar)):
                blocks.extend([stmt.orelse, stmt.finalbody])
                blocks.extend(h.body for h in stmt.handlers)
            for block in blocks:
                sub_names, sub_star = _scope_bindings(block)
                names.update(sub_names)
                star = star or sub_star
    return names, star


def _expr_locals(expr: ast.AST) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(expr):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
        elif isinstance(node, ast.arg):
            names.add(node.arg)
    return names


def _check_expr(
    expr: ast.AST | None, defined: set[str], missing: dict[str, int]
) -> None:
    if expr is None:
        return
    allowed = defined | _expr_locals(expr)
    for node in ast.walk(expr):
        if (
            isinstance(node, ast.Name)
            and isinstance(node.ctx, ast.Load)
            and node.id not in allowed
        ):
            missing.setdefault(node.id, node.lineno)


def _check_type_params(
    params: Sequence[ast.type_param],
    defined: set[str],
    missing: dict[str, int],
) -> None:
    for param in params:
        _check_expr(getattr(param, "bound", None), defined, missing)
        _check_expr(getattr(param, "default_value", None), defined, missing)


def _check_scope(
    stmts: Sequence[ast.stmt],
    defined: set[str],
    enclosing: set[str],
    missing: dict[str, int],
) -> None:
    for stmt in stmts:
        if isinstance(stmt, (ast.Import, ast.ImportFrom, ast.Pass)):
            continue
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in stmt.decorator_list:
                _check_expr(dec, defined, missing)
            fn_defined = defined | _type_param_names(stmt.type_params)
            _check_type_params(stmt.type_params, fn_defined, missing)
            for default in (
                *stmt.args.defaults,
                *stmt.args.kw_defaults,
            ):
                _check_expr(default, fn_defined, missing)
            all_args = [
                *stmt.args.posonlyargs,
                *stmt.args.args,
                *stmt.args.kwonlyargs,
            ]
            if stmt.args.vararg is not None:
                all_args.append(stmt.args.vararg)
            if stmt.args.kwarg is not None:
                all_args.append(stmt.args.kwarg)
            for arg in all_args:
                _check_expr(arg.annotation, fn_defined, missing)
            _check_expr(stmt.returns, fn_defined, missing)
            continue
        if isinstance(stmt, ast.ClassDef):
            for dec in stmt.decorator_list:
                _check_expr(dec, defined, missing)
            cls_header = defined | _type_param_names(stmt.type_params)
            _check_type_params(stmt.type_params, cls_header, missing)
            for base in stmt.bases:
                _check_expr(base, cls_header, missing)
            for kw in stmt.keywords:
                _check_expr(kw.value, cls_header, missing)
            cls_names, cls_star = _scope_bindings(stmt.body)
            if not cls_star:
                cls_enclosing = cls_header | {stmt.name}
                _check_scope(
                    stmt.body,
                    cls_enclosing | cls_names,
                    cls_enclosing,
                    missing,
                )
            continue
        if isinstance(stmt, ast.TypeAlias):
            ta_defined = defined | _type_param_names(stmt.type_params)
            _check_type_params(stmt.type_params, ta_defined, missing)
            _check_expr(stmt.value, ta_defined, missing)
            continue
        if isinstance(stmt, ast.AnnAssign):
            rhs_defined = (defined - _target_names(stmt.target)) | enclosing
            _check_expr(stmt.annotation, rhs_defined, missing)
            _check_expr(stmt.value, rhs_defined, missing)
            continue
        if isinstance(stmt, ast.Assign):
            targets = {n for t in stmt.targets for n in _target_names(t)}
            rhs_defined = (defined - targets) | enclosing
            _check_expr(stmt.value, rhs_defined, missing)
            continue
        if isinstance(stmt, ast.If):
            _check_expr(stmt.test, defined, missing)
            _check_scope(stmt.body, defined, enclosing, missing)
            _check_scope(stmt.orelse, defined, enclosing, missing)
            continue
        _check_expr(stmt, defined, missing)


def _parse(source: str, filepath: str) -> cst.Module:
    try:
        return cst.parse_module(source)
    except cst.ParserSyntaxError as exc:
        raise ASTParseError(filepath, str(exc)) from exc


def _parse_snippet(code: str, label: str) -> list[cst.BaseStatement]:
    module = _parse(textwrap.dedent(code).strip("\n") + "\n", label)
    if not module.body:
        raise ValueError(f"{label} is empty")
    return list(module.body)


def _def_name(stmt: cst.CSTNode) -> str | None:
    if isinstance(stmt, (cst.FunctionDef, cst.ClassDef)):
        return stmt.name.value
    return None


def _assigned_names(stmt: cst.CSTNode) -> set[str]:
    names: set[str] = set()
    if not isinstance(stmt, cst.SimpleStatementLine):
        return names
    for small in stmt.body:
        if isinstance(small, cst.Assign):
            for target in small.targets:
                if isinstance(target.target, cst.Name):
                    names.add(target.target.value)
        elif isinstance(small, (cst.AnnAssign, cst.AugAssign)) and isinstance(
            small.target, cst.Name
        ):
            names.add(small.target.value)
        elif type(small).__name__ == "TypeAlias":
            names.add(small.name.value)  # type: ignore[attr-defined]
    return names


def _is_import(stmt: cst.CSTNode) -> bool:
    return isinstance(stmt, cst.SimpleStatementLine) and all(
        isinstance(s, (cst.Import, cst.ImportFrom)) for s in stmt.body
    )


def _is_docstring(stmt: cst.CSTNode) -> bool:
    return (
        isinstance(stmt, cst.SimpleStatementLine)
        and len(stmt.body) == 1
        and isinstance(stmt.body[0], cst.Expr)
        and isinstance(
            stmt.body[0].value, (cst.SimpleString, cst.ConcatenatedString)
        )
    )


def _is_placeholder(stmt: cst.CSTNode) -> bool:
    if not isinstance(stmt, cst.SimpleStatementLine) or len(stmt.body) != 1:
        return False
    small = stmt.body[0]
    return isinstance(small, cst.Pass) or (
        isinstance(small, cst.Expr) and isinstance(small.value, cst.Ellipsis)
    )


def _index_of(body: Sequence[cst.BaseStatement], name: str) -> int:
    for index, stmt in enumerate(body):
        if _def_name(stmt) == name:
            return index
    return -1


def _leading_lines(stmt: cst.BaseStatement) -> Sequence[cst.EmptyLine]:
    if isinstance(stmt, (cst.SimpleStatementLine, cst.BaseCompoundStatement)):
        return stmt.leading_lines
    return ()


def _header_end(body: Sequence[cst.BaseStatement]) -> int:
    """Index after the module docstring, imports and leading simple stmts."""
    index = 0
    while index < len(body) and isinstance(
        body[index], cst.SimpleStatementLine
    ):
        index += 1
    return index


def _import_insert_index(body: Sequence[cst.BaseStatement]) -> int:
    last_import = -1
    for index, stmt in enumerate(body[: _header_end(body)]):
        if _is_import(stmt):
            last_import = index
    if last_import >= 0:
        return last_import + 1
    return 1 if body and _is_docstring(body[0]) else 0


def _same_from_module(
    module: cst.Module, a: cst.ImportFrom, b: cst.ImportFrom
) -> bool:
    if isinstance(a.names, cst.ImportStar) or isinstance(
        b.names, cst.ImportStar
    ):
        return False
    if len(a.relative) != len(b.relative):
        return False
    a_mod = module.code_for_node(a.module) if a.module is not None else ""
    b_mod = module.code_for_node(b.module) if b.module is not None else ""
    return a_mod == b_mod


def _with_blank_lines(stmt: cst.BaseStatement, count: int) -> cst.BaseStatement:
    if not isinstance(stmt, (cst.FunctionDef, cst.ClassDef)):
        return stmt
    comments = [line for line in stmt.leading_lines if line.comment is not None]
    return stmt.with_changes(
        leading_lines=[cst.EmptyLine(indent=False)] * count + comments
    )


def _stub_body(body: cst.BaseSuite) -> cst.IndentedBlock:
    statements: list[cst.BaseStatement] = []
    if (
        isinstance(body, cst.IndentedBlock)
        and body.body
        and _is_docstring(body.body[0])
    ):
        statements.append(body.body[0])
    statements.append(cst.SimpleStatementLine([cst.Expr(cst.Ellipsis())]))
    return cst.IndentedBlock(body=statements)


_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
type _Definition = ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef


def _is_doc_expr(stmt: ast.stmt) -> bool:
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and isinstance(stmt.value.value, str)
    )


def _signals_not_implemented(stmt: ast.stmt) -> bool:
    # `...` is the Protocol/overload idiom; `pass` would silently return None.
    if (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and stmt.value.value is Ellipsis
    ):
        return True
    if isinstance(stmt, ast.Raise) and stmt.exc is not None:
        exc = stmt.exc.func if isinstance(stmt.exc, ast.Call) else stmt.exc
        return isinstance(exc, ast.Name) and exc.id == "NotImplementedError"
    return False


def _implemented_parts(node: ast.stmt, where: str) -> list[str]:
    """Places where a contract stub implements behaviour instead of a stub."""
    if isinstance(node, _FUNCTIONS):
        body = node.body[1:] if _is_doc_expr(node.body[0]) else node.body
        if len(body) == 1 and _signals_not_implemented(body[0]):
            return []
        return [f"{where}: body must only `raise NotImplementedError`"]
    if not isinstance(node, ast.ClassDef):
        return []
    errors: list[str] = []
    for stmt in node.body:
        if isinstance(stmt, (*_FUNCTIONS, ast.ClassDef)):
            errors.extend(_implemented_parts(stmt, f"{where}.{stmt.name}"))
        elif not (
            isinstance(stmt, (ast.Assign, ast.AnnAssign, ast.Pass))
            or _is_doc_expr(stmt)
            or _signals_not_implemented(stmt)
        ):
            errors.append(
                f"{where}: class bodies may only declare fields and stubs"
            )
    return errors


def _literal_all(tree: ast.Module) -> list[str] | None:
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            targets, value = stmt.targets, stmt.value
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            targets, value = [stmt.target], stmt.value
        else:
            continue
        if not any(
            isinstance(t, ast.Name) and t.id == "__all__" for t in targets
        ):
            continue
        if isinstance(value, (ast.List, ast.Tuple)) and all(
            isinstance(e, ast.Constant) and isinstance(e.value, str)
            for e in value.elts
        ):
            return [e.value for e in value.elts]  # type: ignore[attr-defined]
        raise ValueError("cannot extend a non-literal `__all__`")
    return None


def _decorated(node: _Definition, header: str) -> str:
    decorators = " ".join(f"@{ast.unparse(d)}" for d in node.decorator_list)
    return f"{decorators} {header}".strip()


def _collect_signatures(
    body: Sequence[ast.stmt], prefix: str, sigs: dict[str, str]
) -> None:
    """Declaration headers only: bodies and values may change freely."""
    for node in body:
        if isinstance(node, _FUNCTIONS):
            kind = (
                "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
            )
            returns = f" -> {ast.unparse(node.returns)}" if node.returns else ""
            sigs[prefix + node.name] = _decorated(
                node,
                f"{kind} {node.name}({ast.unparse(node.args)}){returns}",
            )
        elif isinstance(node, ast.ClassDef):
            bases = ", ".join(
                ast.unparse(b) for b in (*node.bases, *node.keywords)
            )
            sigs[prefix + node.name] = _decorated(
                node, f"class {node.name}({bases})"
            )
            if not prefix:
                _collect_signatures(node.body, f"{node.name}.", sigs)
        elif isinstance(node, ast.AnnAssign) and isinstance(
            node.target, ast.Name
        ):
            name = node.target.id
            sigs[prefix + name] = f"{name}: {ast.unparse(node.annotation)}"
        elif isinstance(node, ast.TypeAlias):
            sigs[prefix + node.name.id] = ast.unparse(node)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                for name in _target_names(target):
                    sigs[prefix + name] = name


class PythonDriver(LanguageDriver):
    case_marker_files = ("conftest.py",)
    name = "python"
    extensions = (".py", ".pyi")
    default_test_target: tuple[str, ...] = ()
    test_profile = PythonTestProfile()
    default_test_command = (
        "uv run python -m pytest -q -p no:cacheprovider {targets}"
    )
    default_sdks = ("uv",)
    gitignore_entries = (".venv/",)
    marker_files: tuple[str, ...] = ()

    def is_test_file(self, filepath: str) -> bool:
        path = PurePosixPath(filepath)
        name = path.name
        if not name.endswith(".py"):
            return False
        in_test_dir = any(part in ("tests", "test") for part in path.parts[:-1])
        return (
            in_test_dir
            or name.startswith("test_")
            or name.endswith("_test.py")
            or name == "conftest.py"
        )

    def package_facade(self, filepath: str) -> str | None:
        path = PurePosixPath(filepath)
        if path.name != "__init__.py" or self.is_test_file(filepath):
            return None
        return str(path.parent)

    def check_syntax(self, source: str, filepath: str) -> None:
        try:
            ast.parse(source, filename=filepath)
        except SyntaxError as exc:
            location = (
                f"line {exc.lineno}, column {exc.offset}"
                if exc.lineno
                else "unknown location"
            )
            raise ASTParseError(
                filepath, f"{exc.msg} ({location}): {(exc.text or '').strip()}"
            ) from exc
        _parse(source, filepath)

    def check_modules(
        self, root: Path | None, sources: dict[str, str]
    ) -> list[str]:
        errors: list[str] = []
        for rel, source in sources.items():
            tree = ast.parse(source, filename=rel)
            mod_names, star = _scope_bindings(tree.body)
            if star:
                continue
            missing: dict[str, int] = {}
            enclosing = set(_BUILTINS)
            _check_scope(tree.body, enclosing | mod_names, enclosing, missing)
            errors.extend(
                f"contract {rel}: undefined name {name!r} (line {lineno}); "
                "add its import to the contract's `imports`"
                for name, lineno in missing.items()
            )
        return errors

    # ------------------------------------------------------------- inspection

    def inspect_exports(self, source: str, filepath: str) -> str:
        module = _parse(source, filepath)
        kept: list[cst.BaseStatement] = []
        for index, stmt in enumerate(module.body):
            if (index == 0 and _is_docstring(stmt)) or _is_import(stmt):
                kept.append(stmt)
            elif isinstance(stmt, cst.FunctionDef):
                kept.append(stmt.with_changes(body=_stub_body(stmt.body)))
            elif isinstance(stmt, cst.ClassDef):
                kept.append(self._class_outline(stmt))
            elif _assigned_names(stmt):
                kept.append(self._shorten(module, stmt))
        return module.with_changes(body=kept, footer=[]).code

    def _class_outline(self, node: cst.ClassDef) -> cst.ClassDef:
        members: list[cst.BaseStatement] = []
        inner = (
            node.body.body if isinstance(node.body, cst.IndentedBlock) else []
        )
        for index, stmt in enumerate(inner):
            if (index == 0 and _is_docstring(stmt)) or _assigned_names(stmt):
                members.append(stmt)
            elif isinstance(stmt, cst.FunctionDef):
                members.append(stmt.with_changes(body=_stub_body(stmt.body)))
            elif isinstance(stmt, cst.ClassDef):
                members.append(self._class_outline(stmt))
        if not members:
            members.append(cst.SimpleStatementLine([cst.Expr(cst.Ellipsis())]))
        return node.with_changes(body=cst.IndentedBlock(body=members))

    @staticmethod
    def _shorten(
        module: cst.Module, stmt: cst.BaseStatement
    ) -> cst.BaseStatement:
        if len(module.code_for_node(stmt)) <= _LONG_STATEMENT:
            return stmt
        name = sorted(_assigned_names(stmt))[0]
        size = len(module.code_for_node(stmt))
        return cst.parse_statement(
            f"{name} = ...  # value elided ({size} chars)\n"
        )

    def has_symbol(self, source: str, symbol: str) -> bool:
        module = _parse(source, "<source>")
        parent, _, name = symbol.rpartition(".")
        if parent:
            index = _index_of(list(module.body), parent)
            if index < 0:
                return False
            cls = module.body[index]
            inner = (
                list(cls.body.body)
                if isinstance(cls.body, cst.IndentedBlock)
                else []
            )
            return _index_of(inner, name) >= 0 or any(
                name in _assigned_names(s) for s in inner
            )
        return _index_of(list(module.body), name) >= 0 or any(
            name in _assigned_names(s) for s in module.body
        )

    # -------------------------------------------------------------- mutation

    def _locate_class(
        self, module: cst.Module, name: str
    ) -> tuple[int, cst.ClassDef]:
        index = _index_of(list(module.body), name)
        if index < 0 or not isinstance(module.body[index], cst.ClassDef):
            raise SymbolNotFoundError(
                f"class {name!r} not found at module level"
            )
        return index, module.body[index]  # type: ignore[return-value]

    def replace_node(
        self, source: str, target: str, new_code: str, parent_class: str | None
    ) -> str:
        if parent_class is None and "." in target:
            parent_class, target = target.rsplit(".", 1)
        module = _parse(source, "<source>")
        replacement = _parse_snippet(new_code, "new_code")
        if len(replacement) != 1 or _def_name(replacement[0]) is None:
            raise ValueError(
                "new_code must contain exactly one function or class definition"
            )
        new_node = replacement[0]
        body: list[cst.BaseStatement] = list(module.body)
        if parent_class:
            cls_index, cls = self._locate_class(module, parent_class)
            inner: list[cst.BaseStatement] = (
                list(cls.body.body)
                if isinstance(cls.body, cst.IndentedBlock)
                else []
            )
            index = _index_of(inner, target)
            if index < 0:
                raise SymbolNotFoundError(f"{parent_class}.{target} not found")
            inner[index] = new_node.with_changes(
                leading_lines=_leading_lines(inner[index])
            )
            body[cls_index] = cls.with_changes(
                body=cst.IndentedBlock(body=inner)
            )
        else:
            index = _index_of(body, target)
            if index < 0:
                raise SymbolNotFoundError(
                    f"{target!r} not found at module level"
                )
            body[index] = new_node.with_changes(
                leading_lines=_leading_lines(body[index])
            )
        return module.with_changes(body=body).code

    def insert_node(
        self,
        source: str,
        target_class: str | None,
        new_code: str,
        position: str = "append",
    ) -> str:
        kind, anchor = parse_position(position)
        module = _parse(source, "<source>")
        new_nodes = _parse_snippet(new_code, "new_code")
        body: list[cst.BaseStatement] = list(module.body)

        if target_class:
            cls_index, cls = self._locate_class(module, target_class)
            inner: list[cst.BaseStatement] = (
                list(cls.body.body)
                if isinstance(cls.body, cst.IndentedBlock)
                else []
            )
            if len(inner) == 1 and _is_placeholder(inner[0]):
                inner = []
            self._reject_duplicates(inner, new_nodes, target_class)
            start = 1 if inner and _is_docstring(inner[0]) else 0
            index = self._insertion_index(inner, kind, anchor, prepend_at=start)
            prepared = [
                _with_blank_lines(n, 1 if index + i > 0 else 0)
                for i, n in enumerate(new_nodes)
            ]
            inner[index:index] = prepared
            body[cls_index] = cls.with_changes(
                body=cst.IndentedBlock(body=inner)
            )
        else:
            self._reject_duplicates(body, new_nodes, "module")
            index = self._insertion_index(
                body, kind, anchor, prepend_at=_header_end(body)
            )
            prepared = [
                _with_blank_lines(n, 2 if index + i > 0 else 0)
                for i, n in enumerate(new_nodes)
            ]
            body[index:index] = prepared
        return module.with_changes(body=body).code

    @staticmethod
    def _reject_duplicates(
        scope: Sequence[cst.BaseStatement],
        new_nodes: Sequence[cst.BaseStatement],
        where: str,
    ) -> None:
        existing = {_def_name(s) for s in scope} - {None}
        for node in new_nodes:
            name = _def_name(node)
            if name in existing:
                raise DuplicateSymbolError(
                    f"{name!r} already exists in {where}; "
                    "use replace_ast_node instead"
                )

    @staticmethod
    def _insertion_index(
        scope: Sequence[cst.BaseStatement],
        kind: str,
        anchor: str | None,
        prepend_at: int,
    ) -> int:
        if kind == "append":
            return len(scope)
        if kind == "prepend":
            return prepend_at
        index = _index_of(scope, anchor or "")
        if index < 0:
            raise SymbolNotFoundError(f"anchor {anchor!r} not found")
        return index if kind == "before" else index + 1

    def upsert_module_statement(
        self,
        source: str,
        statement_type: str,
        variable_name: str,
        statement_code: str,
    ) -> str:
        if statement_type not in _STATEMENT_TYPES:
            raise ValueError(
                f"statement_type must be one of {sorted(_STATEMENT_TYPES)}"
            )
        module = _parse(source, "<source>")
        new_nodes = _parse_snippet(statement_code, "statement_code")
        if len(new_nodes) != 1 or variable_name not in _assigned_names(
            new_nodes[0]
        ):
            raise ValueError(
                f"statement_code must be a single statement "
                f"assigning {variable_name!r}"
            )
        new_node = new_nodes[0]
        used = {
            n.id
            for n in ast.walk(ast.parse(statement_code))
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
        }
        body: list[cst.BaseStatement] = list(module.body)
        last_ref = max(
            (i for i, s in enumerate(body) if _def_name(s) in used),
            default=-1,
        )
        for index, stmt in enumerate(body):
            if variable_name in _assigned_names(stmt):
                if index > last_ref:
                    body[index] = new_node.with_changes(
                        leading_lines=_leading_lines(stmt)
                    )
                    return module.with_changes(body=body).code
                body.pop(index)
                last_ref -= 1
                break
        if last_ref >= 0:
            spaced = new_node.with_changes(
                leading_lines=[cst.EmptyLine(indent=False)] * 2
            )
            body.insert(last_ref + 1, spaced)
        else:
            body.insert(_header_end(body), new_node)
        return module.with_changes(body=body).code

    def add_import(self, source: str, import_statement: str) -> str:
        module = _parse(source, "<source>")
        nodes = _parse_snippet(import_statement, "import_statement")
        new_stmt = nodes[0]
        if (
            len(nodes) != 1
            or not isinstance(new_stmt, cst.SimpleStatementLine)
            or not _is_import(new_stmt)
            or len(new_stmt.body) != 1
        ):
            raise ValueError(
                "import_statement must be a single `import x` or "
                "`from x import y` statement"
            )
        new_import = new_stmt.body[0]
        body: list[cst.BaseStatement] = list(module.body)
        header = _header_end(body)

        if isinstance(new_import, cst.ImportFrom) and not isinstance(
            new_import.names, cst.ImportStar
        ):
            wanted = list(new_import.names)
            for index, stmt in enumerate(body[:header]):
                if (
                    not isinstance(stmt, cst.SimpleStatementLine)
                    or not _is_import(stmt)
                    or len(stmt.body) != 1
                ):
                    continue
                existing = stmt.body[0]
                if (
                    not isinstance(existing, cst.ImportFrom)
                    or isinstance(existing.names, cst.ImportStar)
                    or not _same_from_module(module, existing, new_import)
                ):
                    continue
                present = {
                    module.code_for_node(a).strip(" ,") for a in existing.names
                }
                missing = [
                    a
                    for a in wanted
                    if module.code_for_node(a).strip(" ,") not in present
                ]
                if not missing:
                    return source
                names = [
                    a.with_changes(comma=cst.MaybeSentinel.DEFAULT)
                    for a in (*existing.names, *missing)
                ]
                merged = existing.with_changes(
                    names=names, lpar=None, rpar=None
                )
                body[index] = stmt.with_changes(body=[merged])
                return module.with_changes(body=body).code
        else:
            normalized = module.code_for_node(new_stmt).strip()
            if any(
                module.code_for_node(s).strip() == normalized
                for s in body[:header]
                if _is_import(s)
            ):
                return source

        body.insert(_import_insert_index(body), new_stmt)
        return module.with_changes(body=body).code

    # --------------------------------------------------- interface contracts

    def new_module(self, root: Path | None, rel: str, doc: str) -> str:
        text = doc.strip()
        if not text:
            return ""
        if '"""' in text or text.endswith("\\"):
            raise ValueError('doc must not contain """ or end with a backslash')
        return f'"""{text}"""\n'

    def stub_errors(self, symbol: str, code: str) -> list[str]:
        try:
            tree = ast.parse(textwrap.dedent(code).strip("\n") + "\n")
        except SyntaxError as exc:
            return [f"invalid syntax (line {exc.lineno}): {exc.msg}"]
        body = tree.body
        if any(isinstance(s, (ast.Import, ast.ImportFrom)) for s in body):
            return ["imports belong in the contract's `imports`, not `code`"]
        if len(body) != 1:
            return [
                "`code` must hold exactly one declaration, "
                f"found {len(body)} statements"
            ]
        node = body[0]
        parent, _, name = symbol.rpartition(".")
        if parent:
            if not isinstance(node, _FUNCTIONS) or node.name != name:
                return [f"`code` must be a single `def {name}` method"]
        elif isinstance(node, (*_FUNCTIONS, ast.ClassDef)):
            if node.name != name:
                return [f"`code` declares {node.name!r}, expected {name!r}"]
        elif (
            not isinstance(node, (ast.Assign, ast.AnnAssign, ast.TypeAlias))
            or name not in _scope_bindings([node])[0]
        ):
            return [f"`code` must be a def, class or assignment of {name!r}"]
        return _implemented_parts(node, symbol)

    def set_exports(self, source: str, names: list[str]) -> str:
        if not names:
            return source
        current = _literal_all(ast.parse(source)) or []
        merged = current + [n for n in names if n not in current]
        if merged == current:
            return source
        items = ", ".join(f'"{n}"' for n in merged)
        return self.upsert_module_statement(
            source, "export", "__all__", f"__all__ = [{items}]"
        )

    def binds(self, source: str, name: str) -> bool:
        names, star = _scope_bindings(ast.parse(source).body)
        return star or name in names

    # ------------------------------------------------- interface preservation

    def signatures(self, source: str) -> dict[str, str]:
        sigs: dict[str, str] = {}
        _collect_signatures(ast.parse(source).body, "", sigs)
        return sigs

    def is_public(self, key: str) -> bool:
        return all(
            not part.startswith("_")
            or (part.startswith("__") and part.endswith("__"))
            for part in key.split(".")
        )

    # ----------------------------------------------------- structural merge

    def units(self, source: str, filepath: str) -> list[Unit]:
        module = _parse(source, filepath)
        units: list[Unit] = []
        if module.header:
            units.append(
                Unit(
                    "header",
                    "".join(
                        module.code_for_node(line) for line in module.header
                    ),
                )
            )
        seen: list[Unit] = []
        for index, stmt in enumerate(module.body):
            code = module.code_for_node(stmt)
            stable = True
            if index == 0 and _is_docstring(stmt):
                key = "docstring"
            elif (name := _def_name(stmt)) is not None:
                key = f"def:{name}"
            elif _is_import(stmt):
                key = f"import:{code.strip()}"
            elif names := _assigned_names(stmt):
                key = "assign:" + ",".join(sorted(names))
            else:
                key = (
                    "stmt:"
                    + hashlib.sha1(code.strip().encode()).hexdigest()[:12]
                )
                stable = False
            seen.append(Unit(key, code, stable))
        units.extend(mark_repeated(seen))
        if module.footer:
            units.append(
                Unit(
                    "footer",
                    "".join(
                        module.code_for_node(line) for line in module.footer
                    ),
                )
            )
        return units

    def render_units(self, units: list[Unit]) -> str:
        return "".join(
            u.code if u.code.endswith("\n") else u.code + "\n" for u in units
        )

    def merge_blockers(self, source: str, filepath: str) -> list[str]:
        if self.render_units(self.units(source, filepath)) != source:
            return [f"<{filepath} cannot be split losslessly>"]
        return []

    # ---------------------------------------------------------------- tooling

    def format(
        self, source: str, filepath: str, cwd: Path | None = None
    ) -> str:
        if self.formatter_override:
            return run_formatter(self.formatter_override, source, cwd)
        sorted_source = run_formatter(
            [
                "ruff",
                "check",
                "--select",
                "I",
                "--fix",
                "--exit-zero",
                "--quiet",
                "--stdin-filename",
                filepath,
                "-",
            ],
            source,
            cwd,
        )
        return run_formatter(
            ["ruff", "format", "--quiet", "--stdin-filename", filepath, "-"],
            sorted_source,
            cwd,
        )

    def test_targets(
        self, files: list[str], root: Path | None = None
    ) -> list[str]:
        return sorted({f for f in files if f.endswith(".py")})

    def test_repair_violations(
        self, before_source: str, after_source: str, filepath: str
    ) -> list[str]:
        self.check_syntax(after_source, filepath)
        before_tree = ast.parse(before_source, filename=filepath)
        after_tree = ast.parse(after_source, filename=filepath)
        before_tests = _python_test_cases(before_tree)
        after_tests = _python_test_cases(after_tree)
        violations: list[str] = []
        removed = sorted(set(before_tests) - set(after_tests))
        if removed:
            violations.append(
                f"{filepath}: removed or renamed test case(s): "
                + ", ".join(removed)
            )
        for name, (skip_markers, has_check) in sorted(after_tests.items()):
            prev_skips, prev_check = before_tests.get(name, (set(), False))
            new_skips = sorted(skip_markers - prev_skips)
            if new_skips:
                violations.append(
                    f"{filepath}: {name} added skip/xfail marker(s): "
                    + ", ".join(new_skips)
                )
            if prev_check and not has_check:
                violations.append(
                    f"{filepath}: {name} removed all assertions/checks"
                )
        return violations

    def test_units(self, source: str, filepath: str) -> dict[str, TestUnit]:
        self.check_syntax(source, filepath)
        tree = ast.parse(source, filename=filepath)
        lines = source.splitlines(keepends=True)
        units: dict[str, TestUnit] = {}

        offsets = [0]
        for line in lines:
            offsets.append(offsets[-1] + len(line.encode()))

        def add(
            node: ast.FunctionDef | ast.AsyncFunctionDef,
            prefix: str = "",
            inherited: frozenset[str] = frozenset(),
        ) -> None:
            if node.name.startswith("test"):
                first = (
                    min([node.lineno, *(d.lineno for d in node.decorator_list)])
                    - 1
                )
                units[f"{prefix}{node.name}"] = TestUnit(
                    "".join(lines[first : node.end_lineno]),
                    inherited | _case_markers(node.decorator_list),
                    offsets[first],
                    offsets[node.end_lineno or node.lineno],
                )

        for stmt in tree.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                add(stmt)
            elif isinstance(stmt, ast.ClassDef) and _is_test_class(stmt):
                class_cases = _case_markers(stmt.decorator_list)
                for item in stmt.body:
                    if isinstance(
                        item, (ast.FunctionDef, ast.AsyncFunctionDef)
                    ):
                        add(item, f"{stmt.name}.", class_cases)
        return units

    def case_control(
        self,
        filepath: str,
        name: str,
        case_id: str,
        root: Path | None = None,
    ) -> tuple[list[str], str]:
        node_id = f"{filepath}::{name.replace('.', '::')}"
        return [node_id], node_id

    def asserts_expected(self, unit: TestUnit, expected: str) -> bool:
        tree = ast.parse(textwrap.dedent(unit.code))
        # A single direct equality is attributable to this case. More complex
        # checks (helpers, parameter tables, multiple assertions) need a human.
        fn = tree.body[0]
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return False
        checks = [n for n in ast.walk(fn) if isinstance(n, ast.Assert)]
        if len(checks) != 1 or checks[0] not in fn.body:
            return False
        comp = checks[0].test
        if (
            not isinstance(comp, ast.Compare)
            or len(comp.ops) != 1
            or not isinstance(comp.ops[0], (ast.Eq, ast.Is))
        ):
            return False
        try:
            value = ast.literal_eval(comp.comparators[0])
        except ValueError, SyntaxError:
            return False
        try:
            planned = ast.literal_eval(expected)
        except ValueError, SyntaxError:
            planned = expected
        return type(value) is type(planned) and value == planned

    def case_marker_setup(self, root: Path) -> dict[str, str]:
        # pytest's `--strict-markers` rejects an unregistered `case` marker.
        # A root conftest registers it for every test under the project
        # without editing the human-owned pytest configuration files.
        project = root / "pyproject.toml"
        if project.is_file() and not any(
            (root / p).exists()
            for p in (
                "pytest.toml",
                ".pytest.toml",
                "pytest.ini",
                ".pytest.ini",
            )
        ):
            pytest_cfg = (
                tomllib.loads(project.read_text(encoding="utf-8"))
                .get("tool", {})
                .get("pytest", {})
            )
            markers = pytest_cfg.get("ini_options", pytest_cfg).get(
                "markers", []
            )
            if isinstance(markers, list) and any(
                isinstance(m, str) and re.match(r"^case\s*[:(]", m.strip())
                for m in markers
            ):
                return {}
        conftest = root / "conftest.py"
        if conftest.is_symlink():
            raise ValueError(
                "register the case marker in pytest configuration rather "
                "than modifying a symlinked conftest.py"
            )
        source = (
            conftest.read_text(encoding="utf-8") if conftest.is_file() else ""
        )
        suffix = ""
        while True:
            hook = CASE_MARKER_CONFTEST.replace(
                "pytest_configure_faberflow_case",
                f"pytest_configure_faberflow_case{suffix}",
            ).replace("_faberflow_hookimpl", f"_faberflow_hookimpl{suffix}")
            if hook in source:
                return {}
            if (
                f"pytest_configure_faberflow_case{suffix}" not in source
                and f"_faberflow_hookimpl{suffix}" not in source
            ):
                break
            suffix += "_"
        return {"conftest.py": source + ("\n\n" if source else "") + hook}


CASE_MARKER_LINE = "case(case_id): planned test case this test implements"
CASE_MARKER_CONFTEST = (
    "from pytest import hookimpl as _faberflow_hookimpl\n\n\n"
    '@_faberflow_hookimpl(specname="pytest_configure")\n'
    "def pytest_configure_faberflow_case(config):\n"
    "    config.addinivalue_line(\n"
    f'        "markers", {CASE_MARKER_LINE!r}\n'
    "    )\n"
)


def _case_markers(decorators: Sequence[ast.expr]) -> frozenset[str]:
    """Case ids from `@pytest.mark.case("T1-...")`, including `pytest.param`."""
    found: set[str] = set()
    for dec in decorators:
        for node in ast.walk(dec):
            if (
                isinstance(node, ast.Call)
                and ast.unparse(node.func).endswith("mark.case")
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                found.add(node.args[0].value)
    return frozenset(found)


def _decorator_skips(decorators: Sequence[ast.expr]) -> set[str]:
    skips: set[str] = set()
    for dec in decorators:
        text = ast.unparse(dec)
        if any(
            tok in text for tok in ("skip", "skipif", "xfail", "unittest.skip")
        ):
            skips.add(f"@{text}")
    return skips


def _is_test_class(node: ast.ClassDef) -> bool:
    if node.name.startswith("Test"):
        return True
    for base in node.bases:
        text = ast.unparse(base)
        if text == "TestCase" or text.endswith(".TestCase"):
            return True
    return False


def _python_test_cases(
    tree: ast.Module,
) -> dict[str, tuple[set[str], bool]]:
    cases: dict[str, tuple[set[str], bool]] = {}

    def inspect_fn(
        node: ast.FunctionDef | ast.AsyncFunctionDef,
        prefix: str = "",
        inherited_skips: set[str] | None = None,
    ) -> None:
        if not node.name.startswith("test_"):
            return
        key = f"{prefix}{node.name}"
        skips = set(inherited_skips or ()) | _decorator_skips(
            node.decorator_list
        )
        has_check = False
        for child in ast.walk(node):
            if isinstance(child, ast.Assert):
                # Reject trivial `assert True` when it is the only check.
                if not (
                    isinstance(child.test, ast.Constant)
                    and child.test.value is True
                ):
                    has_check = True
            elif isinstance(child, ast.Call):
                func_text = ast.unparse(child.func)
                if func_text in (
                    "pytest.skip",
                    "pytest.xfail",
                    "skip",
                    "xfail",
                ) or func_text.endswith((".skip", ".xfail")):
                    skips.add(func_text)
                if (
                    func_text
                    in ("pytest.raises", "pytest.warns", "pytest.fail")
                    or func_text.startswith("assert")
                    or ".assert" in func_text
                ):
                    has_check = True
        cases[key] = (skips, has_check)

    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            inspect_fn(stmt)
        elif isinstance(stmt, ast.ClassDef) and _is_test_class(stmt):
            class_skips = _decorator_skips(stmt.decorator_list)
            for item in stmt.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    inspect_fn(item, f"{stmt.name}.", class_skips)
    return cases
