"""Checks that bind a task's tests to its approved test plan.

The test plan is the human-approved reference for what the tests must cover.
These checks are deterministic: they decide coverage from the tests' case
tags, never from what a model says it did.
"""

from __future__ import annotations

from collections.abc import Mapping

from faberflow.drivers import LanguageDriver, TestUnit
from faberflow.state import TestPlan


def coverage_errors(
    driver: LanguageDriver,
    sources: Mapping[str, str],
    plan: TestPlan,
    baseline: Mapping[str, str] | None = None,
) -> list[str]:
    """Planned cases without a tagged test, and tags naming no planned case."""
    tagged = tagged_tests(driver, sources, baseline)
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
        details = []
        for case_id in unknown:
            locations = (f"{rel}::{name}" for rel, name, _ in tagged[case_id])
            details.append(f"{case_id} ({', '.join(locations)})")
        errors.append(
            "tests are tagged with case id(s) that are not in the test plan: "
            + ", ".join(details)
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


def tagged_tests(
    driver: LanguageDriver,
    sources: Mapping[str, str],
    baseline: Mapping[str, str] | None = None,
) -> dict[str, list[tuple[str, str, TestUnit]]]:
    """Planned case id -> the (file, test name, unit) tagged with it."""
    found: dict[str, list[tuple[str, str, TestUnit]]] = {}
    for rel, source in sources.items():
        original = (baseline or {}).get(rel)
        old = driver.test_units(original, rel) if original else {}
        for name, unit in driver.test_units(source, rel).items():
            if old.get(name) == unit:
                continue
            for case_id in unit.case_ids:
                found.setdefault(case_id, []).append((rel, name, unit))
    return found


def expectation_notes(
    driver: LanguageDriver,
    sources: Mapping[str, str],
    plan: TestPlan,
    baseline: Mapping[str, str] | None = None,
) -> list[str]:
    """Where each planned `expected` literal is asserted, for the reviewer.

    Only a single direct equality can be matched mechanically, so a case that
    is not matched is not a defect: it is a line the reviewer must read.
    """
    tests = tagged_tests(driver, sources, baseline)
    lines: list[str] = []
    for case in plan.cases:
        if not case.expected:
            continue
        verdicts: list[str] = []
        for rel, name, unit in tests.get(case.case_id, []):
            try:
                matched = driver.asserts_expected(unit, case.expected)
            except SyntaxError, ValueError:
                matched = False
            verdicts.append(
                f"{rel}::{name} "
                + (
                    "asserts it literally"
                    if matched
                    else "not matched mechanically; read the assertion"
                )
            )
        lines.append(
            f"- {case.case_id}: expected `{case.expected}`; "
            + ("; ".join(verdicts) or "no tagged test")
        )
    return lines
