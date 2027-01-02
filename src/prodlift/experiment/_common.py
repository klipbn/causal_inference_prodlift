"""Shared two-arm contrasts for randomized trials."""

import math
import warnings
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import replace
from typing import NamedTuple, TypeVar

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.special import stdtr, stdtrit

from ..core._split import market_rows, split_check
from ..core.aggregates import Aggregates
from ..core.checks import Check
from ..core.contracts import Mean, Quantile, Ratio, Trial
from ..core.effect import Effect, Interval, decide_claim
from ..core.errors import DataProblem, NotIdentified
from ..core.i18n import tr
from ..core.registry import lookup
from ..stats.delta import relative

ASSUMPTIONS = ("random_assignment", "no_interference", "independent_units")
M = TypeVar("M", Mean, Ratio, Quantile)
# Contrast coefficients with the unit contributions they multiply.
Cells = Sequence[tuple[float, NDArray[np.float64]]]


class Arm(NamedTuple):
    """Estimate and sampling variance, not the variance of unit outcomes."""

    value: float
    variance: float
    n: int


def metric_for(trial: Trial, name: str, kind: type[M]) -> M:
    for m in trial.metrics:
        if m.name == name and isinstance(m, kind):
            return m
    raise DataProblem(tr("experiment.metric", name=name, kind=kind.__name__))


def treatment(trial: Trial, variant: Hashable | None, level: float) -> Hashable:
    if not 0 < level < 1:
        raise DataProblem(tr("stats.level"))
    data = trial.data

    frame = data.table if isinstance(data, Aggregates) else data
    labels: list[Hashable] = frame[trial.variant].unique().tolist()
    if trial.control not in labels:
        raise DataProblem(tr("experiment.control"))
    labels.remove(trial.control)
    if variant is None and len(labels) == 1:
        return labels[0]
    if variant is None or variant not in labels:
        raise DataProblem(tr("experiment.variant"))
    return variant


def check_size(n: int) -> None:
    if n < 2:
        raise NotIdentified(tr("experiment.small"))


def contributions(
    rows: pd.DataFrame, m: Mean | Ratio, slopes: Mapping[str, float] | None = None
) -> NDArray[np.float64]:
    """Return what each unit adds to the estimate of its arm, up to a constant."""
    if isinstance(m, Ratio):
        y, d = rows[m.numerator], rows[m.denominator]
        y = (y - y.mean() / d.mean() * d) / d.mean()
    else:
        y = rows[m.column]
    for name, slope in (slopes or {}).items():
        y = y - slope * rows[name].fillna(0.0)
    return np.asarray(y, dtype=float)


def arm_cells(
    trial: Trial,
    m: Mean | Ratio,
    variant: Hashable,
    rows: pd.DataFrame | None = None,
    slopes: Mapping[str, float] | None = None,
) -> Cells:
    """Split unit contributions by arm. Aggregated data have none."""
    if rows is None:
        if isinstance(trial.data, Aggregates):
            return ()
        rows = trial.data
    arms = ((1.0, variant), (-1.0, trial.control))
    return [
        (sign, contributions(rows[rows[trial.variant].isin([label])], m, slopes))
        for sign, label in arms
    ]


def skew_check(cells: Cells, name: str = "experiment.skew") -> tuple[Check, ...]:
    """Warn when skewed outcomes in unequal arms make the interval too narrow.

    Skewness cancels between equal arms. Otherwise it stays in the contrast,
    and a normal interval covers less than promised (Hall, 1992). In simulated
    conversions and revenue, 95% intervals covered 94-97% while the skewness of
    the contrast was below 0.25, about 93% at 0.3 and 64-87% above 0.7.
    """
    limit = 0.3
    centred = [x - x.mean() for _, x in cells]
    top = max((float(np.ptp(u)) for u in centred), default=0.0)
    # Rounding noise around a constant has no shape.
    if top <= 1e-12 * max((abs(float(x.mean())) for _, x in cells), default=0.0):
        return ()
    n = sum(len(u) for u in centred)
    second = third = 0.0
    for u in centred:
        u /= top
        square = u * u
        second += float(square.sum())
        third += float(square @ u)
    shape = third / n / (second / n) ** 1.5
    spread = sum(c**2 / len(x) for c, x in cells)
    skew = abs(shape * sum(c**3 / len(x) ** 2 for c, x in cells)) / spread**1.5
    if skew <= limit:
        return ()
    needed = n * (skew / limit) ** 2
    step = 10 ** max(math.floor(math.log10(needed)) - 1, 0)
    params = {"units": math.ceil(needed / step) * step, "summary": True}
    return (Check(name, "warn", False, skew, limit, params),)


def point_only(e: Effect) -> Effect:
    """Keep the requested contrast without independent-unit inference."""
    return replace(
        e.with_checks(Check("study.cluster_assignment", "fail", critical=True)),
        absolute=Interval(e.absolute.value, -math.inf, math.inf),
        relative=None,
        se=None,
        p_value=None,
        inference="none",
    )


def contrast(
    trial: Trial,
    method: str,
    metric: str,
    variant: Hashable,
    treated: Arm,
    control: Arm,
    level: float,
    *,
    paired: tuple[float, float, float] | None = None,
    df: float | None = None,
    checks: tuple[Check, ...] = (),
) -> Effect:
    """Welch contrast of independent estimates. Pass infinite df for Wald inference."""
    a, b = treated, control
    check_size(a.n)
    check_size(b.n)
    value, v, cross, se, df = _contrast_stats(a, b, paired, df)
    width = -float(stdtrit(df, (1 - level) / 2)) * se
    cov = [[v, cross], [cross, b.variance]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        rel = relative(value, b.value, cov, level=level, df=df)
    if market_rows(trial):
        if method != "experiment.budget_split":
            checks = (*checks, Check("study.budget", "fail", critical=True))
    else:
        checks = (*checks, split_check(trial))
    checks = (*trial.issues(), *checks)
    if rel is None:
        checks += (Check("stats.unbounded", "warn"),)
    spec = lookup(method)
    effect = Effect(
        method,
        metric,
        spec.estimands[0],
        Interval(value, value - width, value + width),
        observed=a.value,
        counterfactual=b.value,
        relative=Interval(*rel) if rel else None,
        se=se,
        p_value=float(2 * stdtr(df, -abs(value / se))) if se else None,
        level=level,
        checks=checks,
        claim=decide_claim(method, "random", checks),
        assumptions=spec.assumptions,
        inference=spec.inference,
        n={"units": a.n + b.n, "treated": a.n, "control": b.n},
        meta={
            "variant": variant,
            "control": trial.control,
            "assignment": "random",
            "fingerprint": trial.fingerprint(),
        },
    )
    return point_only(effect) if trial.cluster else effect


def _contrast_stats(
    a: Arm, b: Arm, paired: tuple[float, float, float] | None, df: float | None
) -> tuple[float, float, float, float, float]:
    value = a.value - b.value
    v = a.variance + b.variance
    cross = -b.variance
    if paired is not None:
        # Work with pair differences directly when the common baseline is large.
        value, v, cross = paired
        df = a.n - 1
    se = math.sqrt(v)
    if df is None:
        df = (
            1 / ((a.variance / v) ** 2 / (a.n - 1) + (b.variance / v) ** 2 / (b.n - 1))
            if v
            else math.inf
        )
    return value, v, cross, se, df
