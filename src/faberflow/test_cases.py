"""Checks that bind a task's tests to its approved test plan.

The test plan is the human-approved reference for what the tests must cover.
These checks are deterministic: they decide coverage and the scope of a test
amendment from the tests' case tags, never from what a model says it did.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from faberflow.drivers import LanguageDriver
from faberflow.state import TestPlan


def coverage_errors(
    driver: LanguageDriver,
    sources: Mapping[str, str],
    plan: TestPlan,
) -> list[str]:
    """Planned cases without a tagged test, and tags naming no planned case."""
    tagged: dict[str, list[str]] = {}
    for rel, source in sources.items():
        for case_id, tests in driver.test_case_ids(source, rel).items():
            tagged.setdefault(case_id, []).extend(f"{rel}::{t}" for t in tests)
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
        if was is not None and now is not None and was.code == now.code:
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
        if was is not None and now is not None and was.code == now.code:
            continue
        if now is None:
            errors.append(f"{rel}: removed test {name}")
            continue
        if was is not None and not was.case_ids <= now.case_ids:
            dropped = ", ".join(sorted(was.case_ids - now.case_ids))
            errors.append(f"{rel}: {name} dropped case tag(s) {dropped}")
        tags = now.case_ids | (was.case_ids if was is not None else set())
        if not tags & allowed_set:
            errors.append(
                f"{rel}: {name} changed but is not tagged with "
                + " or ".join(sorted(allowed_set))
            )
    return errors
