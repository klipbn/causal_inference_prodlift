"""Study planning inputs and results."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from ..core._tables import Table
from ..core.checks import Check
from ..core.effect import Effect, EffectTable
from ..decide import Money, Verdict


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


@dataclass(frozen=True)
class Protocol:
    """Declared primary specification and observed launch provenance."""

    method: str
    params: Mapping[str, Any]
    robustness: tuple[str, ...]
    fingerprint: str
    start: Any
    source: str | None
    before_run: bool


@dataclass(frozen=True)
class StudyResult:
    """Results linked to the plan evaluated on the current input."""

    effect: Effect | None
    robustness: EffectTable
    money: Money | None
    verdict: Verdict | None
    protocol: Protocol | None
    exploratory: bool
    plan: PlanReport
    neighbours: EffectTable = field(default_factory=lambda: EffectTable([]))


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
