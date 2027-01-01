"""Unit data and inference for randomized linear contrasts."""

from collections.abc import Hashable

import numpy as np
import pandas as pd
from scipy.special import stdtr, stdtrit

from ..core._split import split_check
from ..core.checks import Check
from ..core.contracts import Mean, Trial
from ..core.effect import Effect, Interval, decide_claim
from ..core.errors import DataProblem
from ..core.i18n import tr
from ..core.registry import lookup
from ._common import check_size, metric_for, point_only, treatment


def units(
    t: Trial, metric: str, variant: Hashable | None, level: float
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    arm = treatment(t, variant, level)
    m = metric_for(t, metric, Mean)
    rows = t.rows()
    rows = rows[rows[t.variant].isin([t.control, arm])]
    z = (rows[t.variant] == arm).to_numpy(dtype=float)
    check_size(int(min(z.sum(), len(z) - z.sum())))
    return rows, z, rows[m.column].to_numpy(dtype=float)


def binary(rows: pd.DataFrame, column: str | None) -> np.ndarray:
    if not column or column not in rows or not rows[column].isin([0, 1]).all():
        raise DataProblem(tr("experiment.binary", column=str(column)))
    return np.asarray(rows[column], dtype=float)


def result(
    t: Trial,
    name: str,
    metric: str,
    level: float,
    n: int,
    value: float,
    se: float,
    df: float,
    extra: tuple[Check, ...] = (),
) -> Effect:
    spec = lookup("experiment." + name)
    width = -float(stdtrit(df, (1 - level) / 2)) * se
    checks = (*extra, *t.issues(), split_check(t))
    effect = Effect(
        spec.id,
        metric,
        spec.estimands[0],
        Interval(value, value - width, value + width),
        se=se,
        p_value=float(2 * stdtr(df, -abs(value / se))) if se else None,
        level=level,
        checks=checks,
        claim=decide_claim(spec.id, "random", checks),
        assumptions=spec.assumptions,
        inference=spec.inference,
        n={"units": n},
        meta={"assignment": "random", "fingerprint": t.fingerprint()},
    )
    return point_only(effect) if t.cluster and name != "cluster" else effect
