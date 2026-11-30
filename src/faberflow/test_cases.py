"""Checks that bind a task's tests to its approved test plan.

The test plan is the human-approved reference for what the tests must cover.
These checks are deterministic: they decide coverage and the scope of a test
amendment from the tests' case tags, never from what a model says it did.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path

from faberflow.drivers import LanguageDriver
from faberflow.state import TestPlan


def coverage_errors(
    driver: LanguageDriver,
    sources: Mapping[str, str],
    plan: TestPlan,
    baseline: Mapping[str, str] | None = None,
) -> list[str]:
    """Planned cases without a tagged test, and tags naming no planned case."""
    tagged: dict[str, list[str]] = {}
    for rel, source in sources.items():
        original = (baseline or {}).get(rel)
        old = driver.test_units(original, rel) if original else {}
        for name, unit in driver.test_units(source, rel).items():
            if old.get(name) == unit:
                continue
            for case_id in unit.case_ids:
                tagged.setdefault(case_id, []).append(f"{rel}::{name}")
    errors: list[str] = []
    missing = [c.case_id for c in plan.cases if c.case_id not in tagged]
    if missing:
        errors.append(
            "no test is tagged with planned case(s) "
            + ", ".join(missing)
            + "; tag each test with the case it implements"
        )
    unknown = sorted(set(tagged) - plan.case_ids)
    if unknown:
        errors.append(
            "tests are tagged with case id(s) that are not in the test plan: "
            + ", ".join(
                f"{case_id} ({', '.join(tagged[case_id])})"
                for case_id in unknown
            )
        )
    return errors


def untagged_tests(
    driver: LanguageDriver, sources: Mapping[str, str]
) -> list[str]:
    return [
        f"{rel}::{name}"
        for rel, source in sources.items()
        for name, unit in driver.test_units(source, rel).items()
        if not unit.case_ids
    ]


def changed_cases(
    driver: LanguageDriver, before: str, after: str, rel: str
) -> set[str]:
    """Case ids of the test functions that differ between two versions."""
    old = driver.test_units(before, rel) if before else {}
    new = driver.test_units(after, rel)
    cases: set[str] = set()
    for name in old.keys() | new.keys():
        was, now = old.get(name), new.get(name)
        if was == now:
            continue
        for unit in (was, now):
            if unit is not None:
                cases |= unit.case_ids
    return cases


def scope_errors(
    driver: LanguageDriver,
    before: str,
    after: str,
    rel: str,
    allowed: Iterable[str],
) -> list[str]:
    """Why changing `rel` from `before` to `after` exceeds the named cases.

    Every changed test must be tagged with one of `allowed`; a test may not be
    deleted and may not drop a case tag, since either removes a planned case.
    """
    allowed_set = set(allowed)
    old = driver.test_units(before, rel) if before else {}
    new = driver.test_units(after, rel)
    errors: list[str] = []
    for name in sorted(old.keys() | new.keys()):
        was, now = old.get(name), new.get(name)
        if was == now:
            continue
        if now is None:
            errors.append(f"{rel}: removed test {name}")
            continue
        if was is not None and not was.case_ids <= now.case_ids:
            dropped = ", ".join(sorted(was.case_ids - now.case_ids))
            errors.append(f"{rel}: {name} dropped case tag(s) {dropped}")
        if was is None or now.case_ids - was.case_ids:
            errors.append(
                f"{rel}: {name} has no original authorization "
                "for a new test or tag"
            )
        tags = was.case_ids if was else frozenset()
        if not tags & allowed_set:
            errors.append(
                f"{rel}: {name} changed but is not tagged with "
                + " or ".join(sorted(allowed_set))
            )
    return errors


def shared_scope(
    driver: LanguageDriver, before: str, after: str, rel: str
) -> bool:
    """Compare everything outside test spans, including fixtures and imports."""

    def skeleton(source: str) -> list[bytes | str]:
        units = driver.test_units(source, rel)
        data, end = source.encode(), 0
        pieces: list[bytes | str] = []
        for name, unit in sorted(units.items(), key=lambda item: item[1].start):
            pieces.extend([data[end : unit.start], name])
            end = unit.end
        return [*pieces, data[end:]]

    return skeleton(before) != skeleton(after)


def amendment_controls(
    driver: LanguageDriver,
    before: str,
    after: str,
    rel: str,
    plan: TestPlan,
    declared: set[str],
    root: Path | None = None,
) -> tuple[list[str], list[tuple[str, list[str], str]]]:
    """For a scope-checked edit, identify human decisions and isolated runs."""
    decisions: list[str] = []
    controls: list[tuple[str, list[str], str]] = []
    old = driver.test_units(before, rel)
    if shared_scope(driver, before, after, rel):
        decisions.append(
            f"{rel}: shared code outside a tagged test changed; "
            "its case scope is unknown"
        )
    for name, unit in driver.test_units(after, rel).items():
        if old.get(name) == unit:
            continue
        if len(unit.case_ids) != 1:
            decisions.append(
                f"{rel}::{name}: cannot isolate the changed row "
                "of a multi-case test"
            )
            continue
        for case_id in sorted(unit.case_ids & declared):
            case = plan.case(case_id)
            assert case is not None
            if case.expected and not driver.asserts_expected(
                unit, case.expected
            ):
                decisions.append(
                    f"{case_id}: cannot verify that {name} asserts "
                    f"the planned expected value `{case.expected}`"
                )
            targets, test_id = driver.case_control(rel, name, case_id, root)
            controls.append((case_id, targets, test_id))
    return decisions, controls
