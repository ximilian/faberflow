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
