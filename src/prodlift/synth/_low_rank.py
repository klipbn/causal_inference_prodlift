"""Common panel masks and cell-weighted ATT for low-rank models."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ..core._panel import Float, PanelArrays
from ..core.checks import Check
from ..core.contracts import Panel
from ..core.effect import Effect, Interval, decide_claim
from ..core.errors import NotIdentified, invalid_field
from ..core.i18n import tr
from ._fit import Mask

ASSUMPTIONS = ("lr.stable",)
COVERAGE = ("test_low_rank.py::test_low_rank",)


@dataclass
class Sample:
    a: PanelArrays
    targets: Mask
    post: Mask
    train: Mask


def sample(panel: Panel, level: float, holes: bool = False) -> Sample:
    if not 0 < level < 1:
        raise invalid_field("level")
    a = panel.arrays()
    d = np.nan_to_num(a.D)
    targets = np.asarray(d.any(axis=1), dtype=np.bool_)
    post = (d > 0) & ~a.launch
    train = (d == 0) & np.isfinite(a.Y)
    if (
        not targets.any()
        or targets.all()
        or (np.diff(d, axis=1) < 0).any()
        or not post[targets].any(1).all()
        or not train.any(1).all()
        or not train[~targets].any(0).all()
        or not np.isfinite(a.Y[targets]).all()
        or (not holes and not np.isfinite(a.Y).all())
    ):
        raise NotIdentified(tr("lr.design"))
    return Sample(a, targets, post, train)


def result(
    name: str,
    s: Sample,
    pred: Float,
    level: float,
    meta: dict[str, Any],
    errors: Float | None = None,
    assumptions: tuple[str, ...] = ASSUMPTIONS,
    offsets: Float | None = None,
    notes: tuple[Check, ...] = (),
) -> Effect:
    a = s.a
    i, t = np.where(s.post)
    w = a.weights[i, t]
    y = a.Y[i, t]
    cf = pred[i, t]
    # Form residuals before restoring large unit intercepts for display.
    gap = y - cf if offsets is None else (y - offsets[i]) - cf
    if offsets is not None:
        cf = cf + offsets[i]
    att = float(np.average(gap, weights=w))
    path = pd.DataFrame(
        {
            "unit": a.units[i],
            "time": a.periods[t],
            "observed": y,
            "counterfactual": cf,
            "gap": gap,
        }
    )
    interval = Interval(att, np.nan, np.nan)
    p = se = minimum = None
    mode = "none"
    checks: tuple[Check, ...] = (Check("lr.none", "warn", params={"summary": True}),)
    if errors is not None:
        mode = "parametric_bootstrap"
        minimum = 1 / (len(errors) + 1)
        se = float(errors.std(ddof=1))
        radius = float(np.quantile(abs(errors), level))
        interval = Interval(att, att - radius, att + radius)
        p = float((1 + np.count_nonzero(abs(errors) >= abs(att))) * minimum)
        checks = (Check("lr.bootstrap", "pass", statistic=minimum, params={"summary": True}),)
    checks = (*checks, *notes)
    design = "staged" if s.targets.sum() > 1 else "single_event"
    return Effect(
        name,
        meta.pop("outcome"),
        "ATT",
        interval,
        level=level,
        observed=float(np.average(y, weights=w)),
        counterfactual=float(np.average(cf, weights=w)),
        p_value=p,
        se=se,
        inference=mode,
        checks=checks,
        assumptions=assumptions,
        claim=decide_claim(name, design, checks),
        tables={"path": path},
        n={"treated": int(s.targets.sum()), "donors": int((~s.targets).sum()), "cells": len(y)},
        meta={**meta, "min_p_value": minimum},
    )
