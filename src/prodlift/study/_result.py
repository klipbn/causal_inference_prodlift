"""Declared protocol and the outcome of a study run."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from ..core.effect import Effect, EffectTable
from ..decide import Money, Verdict
from ._planning import PlanReport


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
