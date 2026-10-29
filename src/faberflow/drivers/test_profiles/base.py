"""Common interface for per-language test-runner output interpretation."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod

from faberflow.state import TestOutcome


class TestProfile(ABC):
    __test__ = False

    keep: re.Pattern[str]
    noise: re.Pattern[str]

    @abstractmethod
    def classify(self, exit_code: int, output: str) -> TestOutcome: ...

    @abstractmethod
    def failed_test_ids(self, output: str) -> frozenset[str]:
        """Ids of the tests this output reports as failed.

        Used to compare two runs of the same suite (a baseline against a
        candidate) and to judge whether a retry changed anything. Ids must be
        stable across runs and must not depend on timings or paths, so both
        `failure_signature` and the setup baseline diff can rely on them.
        """

    def not_implemented_sources(self, output: str) -> frozenset[str]:
        """Source files whose not-implemented stubs the failures reached."""
        return frozenset()
