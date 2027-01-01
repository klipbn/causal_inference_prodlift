"""Shared two-arm contrasts for randomized trials."""

import math
import warnings
from collections.abc import Hashable
from dataclasses import replace
from typing import NamedTuple, TypeVar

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
