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
    # Only surrounding blank lines are layout; anything else may be semantic.
    return None if code is None else code.strip("\n")


def _shared_order(units: list[Unit], shared: set[str]) -> list[str]:
    return [u.key for u in units if u.key in shared]


def _anonymous(units: list[Unit]) -> list[tuple[str, str | None]]:
    return [(u.key, _norm(u.code)) for u in units if not u.stable]


def _structural_conflicts(
    base: list[Unit], ours: list[Unit], theirs: list[Unit]
) -> list[str]:
    conflicts: list[str] = []
    for side in (base, ours, theirs):
        keys = [u.key for u in side]
        duplicates = sorted({k for k in keys if keys.count(k) > 1})
        conflicts.extend(f"<duplicate unit {k}>" for k in duplicates)
    if conflicts:
        return conflicts
    anon_b, anon_o, anon_t = (_anonymous(x) for x in (base, ours, theirs))
    if anon_o != anon_b and anon_t != anon_b and anon_o != anon_t:
        conflicts.append("<statements without stable identity changed>")
    shared = (
        {u.key for u in base} & {u.key for u in ours} & {u.key for u in theirs}
    )
    order_b, order_o, order_t = (
        _shared_order(x, shared) for x in (base, ours, theirs)
    )
    if order_o != order_b and order_t != order_b and order_o != order_t:
        conflicts.append("<declarations reordered on both sides>")
    return conflicts


def merge_units(
    base: list[Unit], ours: list[Unit], theirs: list[Unit]
) -> tuple[list[Unit], list[str]]:
    conflicts = _structural_conflicts(base, ours, theirs)
    if conflicts:
        return [], conflicts
    b = {u.key: u.code for u in base}
    o = {u.key: u.code for u in ours}
    t = {u.key: u.code for u in theirs}
    stable = {u.key: u.stable for u in (*base, *ours, *theirs)}

    shared = set(b) & set(o) & set(t)
    theirs_reordered = _shared_order(theirs, shared) != _shared_order(
        base, shared
    )
    primary, secondary = (theirs, ours) if theirs_reordered else (ours, theirs)
    order = [u.key for u in primary]
    for index, unit in enumerate(secondary):
        if unit.key in order:
            continue
        predecessor = next(
            (
                secondary[j].key
                for j in range(index - 1, -1, -1)
                if secondary[j].key in order
            ),
            None,
        )
        order.insert(
            order.index(predecessor) + 1 if predecessor else 0, unit.key
        )
    order.extend(k for k in b if k not in order)

    merged: list[Unit] = []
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
            merged.append(Unit(key, chosen, stable[key]))
    return merged, conflicts


def structural_merge(
    driver: LanguageDriver,
    filepath: str,
    base: str | None,
    ours: str | None,
    theirs: str | None,
) -> StructuralMergeResult:
    """Merge three file versions at declaration granularity.

    Returns conflicts for semantic clashes or anything it cannot represent.
    """
    if ours is None or theirs is None:
        side = "integration" if ours is None else "task"
        return StructuralMergeResult(None, [f"<file deleted by {side}>"])
    if ours == theirs or theirs == base:
        return _checked(driver, filepath, ours)
    if ours == base:
        return _checked(driver, filepath, theirs)
    try:
        versions = [v for v in (base, ours, theirs) if v]
        blockers = [
            reason
            for version in versions
            for reason in driver.merge_blockers(version, filepath)
        ]
        if blockers:
            return StructuralMergeResult(None, sorted(set(blockers)))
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
    return _checked(driver, filepath, driver.render_units(merged))


def _checked(
    driver: LanguageDriver, filepath: str, source: str
) -> StructuralMergeResult:
    try:
        driver.check_syntax(source, filepath)
    except ASTParseError as exc:
        return StructuralMergeResult(
            None, [f"<merged result does not parse: {exc.message}>"]
        )
    return StructuralMergeResult(source)
