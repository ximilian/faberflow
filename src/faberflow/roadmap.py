"""Milestone roadmap: an ordered feature list an LLM writes, Faberflow runs.

Each feature becomes one session. A feature's work lands on its integration
branch; a human merges it into the base branch before dependants start.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    model_validator,
)

from faberflow.state import MasterPhase, MasterState

SLUG = r"^[A-Za-z0-9][A-Za-z0-9_-]*$"
# `<milestone>-<feature>` is the session id, which is limited to 64 characters.
MAX_MILESTONE_ID = 31
MAX_FEATURE_ID = 32

_EXAMPLE: dict[str, Any] = {
    "schema_version": 1,
    "milestone_id": "billing-v1",
    "title": "Invoicing",
    "goal": "Customers can be invoiced and see their invoices.",
    "features": [
        {
            "feature_id": "invoice-model",
            "title": "Invoice data model",
            "objective": "Add an Invoice model with line items and totals.",
            "acceptance_criteria": [
                "An invoice total equals the sum of its line items",
                "Negative quantities are rejected",
            ],
        },
        {
            "feature_id": "invoice-export",
            "title": "Invoice export",
            "objective": "Export an invoice as CSV.",
            "acceptance_criteria": ["The CSV has one row per line item"],
            "depends_on": ["invoice-model"],
            "notes": "Reuse the Invoice model; do not change its fields.",
        },
    ],
}


ROADMAP_TEMPLATE = """\
# Faberflow roadmap template. Edit, then run `faberflow roadmap check`.
# Features run in order; `depends_on` may only name earlier features.
schema_version: 1
milestone_id: lorem-ipsum
title: Lorem ipsum milestone
goal: Lorem ipsum dolor sit amet, consectetur adipiscing elit.
features:
  - feature_id: first-feature
    title: Lorem ipsum first feature
    objective: Lorem ipsum dolor sit amet, consectetur adipiscing elit.
    acceptance_criteria:
      - Sed do eiusmod tempor incididunt ut labore
      - Ut enim ad minim veniam, quis nostrud exercitation
  - feature_id: second-feature
    title: Lorem ipsum second feature
    objective: Duis aute irure dolor in reprehenderit in voluptate.
    acceptance_criteria:
      - Excepteur sint occaecat cupidatat non proident
    depends_on:
      - first-feature
    notes: Optional constraints or context for the planner.
"""


class RoadmapError(RuntimeError):
    pass


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Feature(_Model):
    feature_id: str = Field(
        pattern=SLUG,
        max_length=MAX_FEATURE_ID,
        description=(
            "Short unique slug (letters, digits, '-', '_'); part of the "
            "session id."
        ),
    )
    title: str = Field(min_length=1, description="One-line feature name.")
    objective: str = Field(
        min_length=1,
        description=(
            "What to build, in the user's terms. Must be deliverable as one "
            "reviewable change; Faberflow plans and splits it into tasks."
        ),
    )
    acceptance_criteria: list[str] = Field(
        min_length=1,
        description="Observable, testable statements that define done.",
    )
    depends_on: list[str] = Field(
        default_factory=list,
        description=(
            "feature_ids that must be merged into the base branch first. "
            "Only features listed EARLIER in the file are allowed. A feature "
            "cannot see unmerged work, so list every feature whose code this "
            "one uses or changes; omit only for unrelated code."
        ),
    )
    notes: str = Field(
        default="",
        description="Constraints or context for the planner (optional).",
    )


class Roadmap(_Model):
    model_config = ConfigDict(
        extra="forbid", json_schema_extra={"examples": [_EXAMPLE]}
    )

    schema_version: Literal[1] = 1
    milestone_id: str = Field(
        pattern=SLUG,
        max_length=MAX_MILESTONE_ID,
        description="Short unique slug; prefixes the session ids.",
    )
    title: str = Field(min_length=1, description="One-line milestone name.")
    goal: str = Field(
        min_length=1, description="What the milestone achieves, as a whole."
    )
    features: list[Feature] = Field(
        min_length=1,
        description=(
            "Features in execution order. feature_id values are unique and "
            "every depends_on entry names a feature that appears before it."
        ),
    )

    @model_validator(mode="after")
    def _ordered_dependencies(self) -> Roadmap:
        seen: set[str] = set()
        for feature in self.features:
            if feature.feature_id in seen:
                raise ValueError(f"duplicate feature_id {feature.feature_id!r}")
            for dep in feature.depends_on:
                if dep == feature.feature_id:
                    raise ValueError(
                        f"feature {feature.feature_id!r} depends on itself"
                    )
                if dep not in seen:
                    raise ValueError(
                        f"feature {feature.feature_id!r} depends on {dep!r}, "
                        "which is not listed before it"
                    )
            seen.add(feature.feature_id)
        return self

    def session_id(self, feature: Feature) -> str:
        return f"{self.milestone_id}-{feature.feature_id}"


def roadmap_schema() -> dict[str, Any]:
    return Roadmap.model_json_schema()


def parse_roadmap(text: str) -> Roadmap:
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise RoadmapError(f"roadmap is not valid YAML: {exc}") from None
    try:
        return Roadmap.model_validate(data)
    except ValidationError as exc:
        problems = [
            f"{'.'.join(map(str, e['loc'])) or '<root>'}: "
            f"{e['msg'].removeprefix('Value error, ')}"
            for e in exc.errors(include_input=False)
        ]
        raise RoadmapError(
            "invalid roadmap:\n" + "\n".join(f"  - {p}" for p in problems)
        ) from None


def load_roadmap(path: Path) -> Roadmap:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise RoadmapError(f"cannot read roadmap {path}: {exc}") from None
    return parse_roadmap(text)


def feature_objective(roadmap: Roadmap, feature: Feature) -> str:
    """The session objective handed to the business analyst."""
    titles = {f.feature_id: f.title for f in roadmap.features}
    lines = [
        f"Milestone: {roadmap.title}",
        f"Milestone goal: {roadmap.goal}",
        "",
        f"Feature: {feature.title}",
        "",
        feature.objective,
        "",
        "Acceptance criteria:",
        *(f"- {c}" for c in feature.acceptance_criteria),
    ]
    if feature.depends_on:
        built_on = ", ".join(titles[d] for d in feature.depends_on)
        lines += ["", f"Builds on features already merged: {built_on}."]
    if feature.notes:
        lines += ["", f"Notes: {feature.notes}"]
    return "\n".join(lines)


class FeatureStatus(StrEnum):
    NOT_STARTED = "not started"
    WAITING = "waiting"
    IN_PROGRESS = "in progress"
    AWAITING_MERGE = "awaiting merge"
    MERGED = "merged"
    ABORTED = "aborted"


@dataclass(frozen=True)
class FeatureProgress:
    feature: Feature
    session_id: str
    status: FeatureStatus
    detail: str = ""


def feature_progress(
    roadmap: Roadmap,
    state_of: Callable[[str], MasterState | None],
    is_merged: Callable[[str], bool],
) -> list[FeatureProgress]:
    """Derive each feature's status from its session and the base branch."""
    progress: list[FeatureProgress] = []
    status_of: dict[str, FeatureStatus] = {}
    for feature in roadmap.features:
        session_id = roadmap.session_id(feature)
        state = state_of(session_id)
        detail = ""
        if state is None:
            unmerged = [
                d
                for d in feature.depends_on
                if status_of[d] is not FeatureStatus.MERGED
            ]
            status = (
                FeatureStatus.WAITING if unmerged else FeatureStatus.NOT_STARTED
            )
            detail = f"needs {', '.join(unmerged)} merged" if unmerged else ""
        elif state.phase is MasterPhase.ABORTED:
            status = FeatureStatus.ABORTED
            detail = state.error
        elif state.phase is MasterPhase.COMPLETED:
            merged = bool(state.approved_commit) and is_merged(
                state.approved_commit
            )
            status = (
                FeatureStatus.MERGED if merged else FeatureStatus.AWAITING_MERGE
            )
            detail = "" if merged else state.integration_branch
        else:
            status = FeatureStatus.IN_PROGRESS
        status_of[feature.feature_id] = status
        progress.append(FeatureProgress(feature, session_id, status, detail))
    return progress


def next_feature(progress: Sequence[FeatureProgress]) -> FeatureProgress | None:
    """A feature in progress first, else the first one that can start."""
    for wanted in (FeatureStatus.IN_PROGRESS, FeatureStatus.NOT_STARTED):
        for item in progress:
            if item.status is wanted:
                return item
    return None


def feature_counts(progress: Sequence[FeatureProgress]) -> tuple[int, int]:
    """(merged, total) features, the progress of a whole milestone."""
    return (
        sum(p.status is FeatureStatus.MERGED for p in progress),
        len(progress),
    )


def milestone_now(progress: Sequence[FeatureProgress]) -> FeatureStatus:
    """The one status a milestone summary shows, most actionable first.

    Prefers what `roadmap run` would do next, so the aggregate view never
    claims "waiting" while a runnable feature exists.
    """
    upcoming = next_feature(progress)
    if upcoming is not None:
        return upcoming.status
    for wanted in (
        FeatureStatus.AWAITING_MERGE,
        FeatureStatus.ABORTED,
        FeatureStatus.WAITING,
    ):
        if any(p.status is wanted for p in progress):
            return wanted
    return FeatureStatus.MERGED


def pending_actions(
    progress: Sequence[FeatureProgress], base_branch: str
) -> list[str]:
    """What only a human can do before the milestone can move on."""
    actions = [
        f"Merge {p.detail or 'its integration branch'} into {base_branch} "
        "(a merge commit or fast-forward; squashing hides it) for "
        f"{p.feature.feature_id!r}."
        for p in progress
        if p.status is FeatureStatus.AWAITING_MERGE
    ]
    return actions + [
        f"Feature {p.feature.feature_id!r} was aborted: run `faberflow reset "
        f"-s {p.session_id}` (or rename it in the roadmap) to start it again."
        for p in progress
        if p.status is FeatureStatus.ABORTED
    ]


def idle_reason(progress: Sequence[FeatureProgress], base_branch: str) -> str:
    """Why nothing can run now, and what the human should do about it."""
    if all(p.status is FeatureStatus.MERGED for p in progress):
        return "Milestone complete: every feature is merged."
    return (
        "\n".join(pending_actions(progress, base_branch))
        or "No feature can start yet."
    )
