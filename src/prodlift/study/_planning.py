"""Study planning inputs and results."""

from dataclasses import dataclass
from typing import Any

import pandas as pd

from ..core._tables import Table
from ..core.checks import Check


@dataclass(frozen=True)
class PlanReport:
    """Ordered alternatives, diagnostics and evidence for the recommendation."""

    table: pd.DataFrame
    recommended: str | None
    checks: tuple[Check, ...]
    missing: tuple[str, ...]
    start: Any
    source: str | None
    adjustment_sets: tuple[frozenset[str], ...] = ()

    @property
    def executable(self) -> bool:
        """Whether the recommendation has an eligible registered estimator."""
        return bool(
            ((self.table.method == self.recommended) & (self.table.status == "eligible")).any()
        )


@dataclass
class _Context:
    data: Table
    flags: set[str]
    checks: list[Check]
    start: Any = None
    source: str | None = None
    treated: int = 0
    pre: int = 0
    post: int = 0
