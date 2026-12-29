"""Joint inference for additive outcomes observed on the same panel."""

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from ..core import registry
from ..core._tables import Table, invalid
from ..core.contracts import Panel
from ..core.effect import Effect, EffectTable
from ..core.errors import NotIdentified
from .plan import _context, _input


def _neighbours(data: Table, primary: Effect, params: Mapping[str, Any]) -> EffectTable:
    """Fit each component and the row sum under the declared specification.

    Outcomes must share a scale and denominator. For linear estimators the
    score of the sum is the sum of unit scores, before cluster aggregation
    and finite-sample corrections. Refitting also keeps joint placebo draws
    and outcome-dependent weights valid for nonlinear estimators.
    """
    if not isinstance(data, Panel) or not data.related:
        return EffectTable([])
    names = [data.outcome, *data.related]
    if len(set(names)) != len(names):
        raise invalid("related")
    total = " + ".join(names)
    while total in data.data:
        total += "_"
    frame = data.data.copy()
    frame[total] = frame[names].astype(float).sum(axis=1, skipna=False)
    rows = [primary]
    method = primary.method
    for name in [*data.related, total]:
        panel = replace(data, data=frame, outcome=name, related=())
        # Preserve exposure history when the original panel was windowed.
        object.__setattr__(panel, "_onsets", data._onsets)
        object.__setattr__(panel, "_first_launch", data._first_launch)
        sample = _input(method, _context(panel, False), panel)
        try:
            rows.append(registry._functions[method](sample, **params))
        except NotIdentified:
            return EffectTable([])
    return EffectTable(rows)
