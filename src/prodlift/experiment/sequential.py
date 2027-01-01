"""Time-uniform and group sequential inference for randomized experiments."""

from collections.abc import Hashable
from dataclasses import replace
from functools import lru_cache
from math import e, inf, log1p, pi, sqrt

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr, ndtri, roots_legendre

from ..core.checks import Check
from ..core.contracts import Mean, Trial
from ..core.effect import Effect, Interval
from ..core.errors import DataProblem
from ..core.i18n import tr
from ..core.registry import method
from ..stats.sequential import confidence_sequence
from ._common import ASSUMPTIONS
from .basic import mean, ratio
from .variance import _metric, cuped


@lru_cache(maxsize=32)
def _boundaries(spending: str, looks: int, level: float) -> tuple[float, ...]:
    """Propagate surviving Brownian mass by Gauss-Legendre quadrature."""
    tail = (1 - level) / 2
    nodes, weights = roots_legendre(max(80, int(16 * sqrt(looks))))
    grid = np.zeros(1)
    mass = np.ones(1)
    previous = 0.0
    bounds = []
    # In units of one increment, transition variance is always one.
    for k in range(1, looks + 1):
        t = k / looks
        spent = (
            2 * ndtr(ndtri(tail / 2) / sqrt(t))
            if spending == "obrien_fleming"
            else tail * log1p((e - 1) * t)
        )
        step = spent - previous
        previous = spent
        if step <= 0:
            raise DataProblem(tr("experiment.schedule"))

        def residual(b: float) -> float:
            return float(mass @ ndtr(grid - b)) - step  # noqa: B023 - solved synchronously

        b = brentq(residual, 0.0, 40 * sqrt(k))
        bounds.append(b / sqrt(k))
        if k < looks:
            new = b * nodes
            kernel = np.exp(-0.5 * (new[:, None] - grid) ** 2)
            mass = (kernel @ mass) * weights * b / sqrt(2 * pi)
            grid = new
    return tuple(bounds)


def _interval(value: float, se: float, n: int, level: float, planned_n: int) -> Interval:
    lo, hi = confidence_sequence(value, se * sqrt(n), n, alpha=1 - level, planned_n=planned_n)
    return Interval(value, lo, hi)


def _decision(result: Effect, interval: Interval, final: bool) -> Effect:
    checks = tuple(c for c in result.checks if c.id != "stats.unbounded")
    blocked = any(c.critical and c.status == "fail" for c in checks)
    crossed = interval.low > 0 or interval.high < 0
    action = "blocked" if blocked else "stop" if crossed else "end" if final else "continue"
    note = Check("monitor." + action, "warn" if blocked else "pass", params={"summary": True})
    return replace(
        result,
        assumptions=(*result.assumptions, "stable_allocation", "finite_variance"),
        absolute=interval,
        relative=None,
        p_value=None,
        checks=(*checks, note),
        meta={**result.meta, "can_stop": action in ("stop", "end"), "crossed": crossed},
    )


@method(
    id="experiment.sequential",
    needs=Trial,
    designs=("random",),
    estimands=("ATE", "ratio_difference"),
    assumptions=(*ASSUMPTIONS, "stable_allocation", "finite_variance"),
    references=("arXiv:2103.06476", "doi:10.1093/biomet/70.3.659"),
    tier="validated",
    golden=("formulas.lan_demets_five_looks",),
    coverage=("test_sequential.py::test_monitoring",),
    inference="sequential",
)
def sequential(
    trial: Trial,
    *,
    metric: str,
    variant: Hashable | None = None,
    planned_n: int = 10000,
    spending: str | None = None,
    look: int | None = None,
    looks: int | None = None,
    level: float = 0.95,
    seed: int = 0,
) -> Effect:
    """Monitor a cumulative mean or ratio difference, using CUPED for metric covariates.

    Fix planned_n (total units in both arms) before the first look. The
    asymptotic Gaussian mixture uses sqrt(n) times the running standard
    error (arXiv:2103.06476). Assume independent units, stable allocation,
    finite positive variance and sufficiently large arms at the first look.

    For Lan-DeMets specify spending ('obrien_fleming' or 'pocock'), total
    looks and one-based look at equally spaced information fractions.
    Stop on first crossing. The final look ends the plan even without evidence.
    Only the absolute interval is adjusted for monitoring.

    Examples
    --------
    >>> import pandas as pd
    >>> t = Trial(pd.DataFrame(dict(v=[0,0,1,1],y=[1,2,1,2])), "v", 0, (Mean("m","y"),))
    >>> sequential(t, metric="m").meta["can_stop"]
    False
    """
    if trial.cluster:
        raise DataProblem(tr("experiment.monitor_family"))
    m = _metric(trial, metric)
    base = cuped if m.covariates else mean if isinstance(m, Mean) else ratio
    result = base(trial, metric=metric, variant=variant, level=level, seed=seed)
    value = result.absolute.value
    se = result.se or 0.0
    if spending is None:
        if look is not None or looks is not None or type(planned_n) is not int or planned_n <= 0:
            raise DataProblem(tr("experiment.schedule"))
        interval = _interval(value, se, result.n["units"], level, planned_n)
        inference = "confidence_sequence"
    else:
        if (
            spending not in ("obrien_fleming", "pocock")
            or type(look) is not int
            or type(looks) is not int
            or not 1 <= look <= looks
        ):
            raise DataProblem(tr("experiment.schedule"))
        width = _boundaries(spending, looks, level)[look - 1] * se if se else inf
        interval = Interval(value, value - width, value + width)
        inference = spending
    return _decision(
        replace(result, inference=inference), interval, look is not None and look == looks
    )
