"""AST-level three-way structural merge of top-level declarations."""

from __future__ import annotations

from dataclasses import dataclass, field

from faberflow.drivers import ASTParseError, LanguageDriver, Unit


@dataclass
class StructuralMergeResult:
    source: str | None
    conflicts: list[str] = field(default_factory=list)

    @property
    def clean(self) -> bool:
        return self.source is not None and not self.conflicts


def _norm(code: str | None) -> str | None:
    return (
        None
        if code is None
        else "\n".join(line.rstrip() for line in code.strip().splitlines())
    )


def merge_units(
    base: list[Unit], ours: list[Unit], theirs: list[Unit]
) -> tuple[list[Unit], list[str]]:
    b = {u.key: u.code for u in base}
    o = {u.key: u.code for u in ours}
    t = {u.key: u.code for u in theirs}

    order = [u.key for u in ours]
    for index, unit in enumerate(theirs):
        if unit.key in order:
            continue
        predecessor = next(
            (
                theirs[j].key
                for j in range(index - 1, -1, -1)
                if theirs[j].key in order
            ),
            None,
        )
        order.insert(
            order.index(predecessor) + 1 if predecessor else 0, unit.key
        )
    order.extend(k for k in b if k not in order)

    merged: list[Unit] = []
    conflicts: list[str] = []
    for key in order:
        bo, oo, to = _norm(b.get(key)), _norm(o.get(key)), _norm(t.get(key))
        if oo == to:
            chosen = o.get(key)
        elif oo == bo:
            chosen = t.get(key)
        elif to == bo:
            chosen = o.get(key)
        else:
            conflicts.append(key)
            continue
        if chosen is not None:
            merged.append(Unit(key, chosen))
    return merged, conflicts


def structural_merge(
    driver: LanguageDriver,
    filepath: str,
    base: str | None,
    ours: str | None,
    theirs: str | None,
) -> StructuralMergeResult:
    """Merge three file versions at declaration granularity.

    Returns conflicts for semantic clashes.
    """
    if ours is None or theirs is None:
        return StructuralMergeResult(None, ["<file deleted on one side>"])
    try:
        base_units = driver.units(base, filepath) if base else []
        merged, conflicts = merge_units(
            base_units,
            driver.units(ours, filepath),
            driver.units(theirs, filepath),
        )
    except ASTParseError as exc:
        return StructuralMergeResult(None, [f"<parse error: {exc.message}>"])
    if conflicts:
        return StructuralMergeResult(None, conflicts)
    source = driver.render_units(merged)
    try:
        driver.check_syntax(source, filepath)
    except ASTParseError as exc:
        return StructuralMergeResult(
            None, [f"<merged result does not parse: {exc.message}>"]
        )
    return StructuralMergeResult(source)
