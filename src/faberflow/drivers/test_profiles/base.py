"""Common interface for per-language test-runner output interpretation."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from faberflow.state import TestOutcome


@dataclass
class ObservedTests:
    """Explicit runner verdicts; parameterized tests may occur in both sets."""

    passed: set[str] = field(default_factory=set)
    failed: set[str] = field(default_factory=set)


class TestProfile(ABC):
    __test__ = False

    keep: re.Pattern[str]
    noise: re.Pattern[str]

    @abstractmethod
    def classify(self, exit_code: int, output: str) -> TestOutcome: ...

    @abstractmethod
    def failed_before_tests(self, exit_code: int, output: str) -> bool:
        """The run failed at startup without an attributable test failure."""

    @abstractmethod
    def observed_tests(self, output: str) -> ObservedTests:
        """Named executions only, using the driver's IDs for tagged tests."""

    @abstractmethod
    def failed_test_ids(self, output: str) -> frozenset[str]:
        """Ids of the tests this output reports as failed.

        Used to compare two runs of the same suite (a baseline against a
        candidate) and to attribute failures per case. Ids must be stable
        across runs and must not depend on timings or paths.
        """
