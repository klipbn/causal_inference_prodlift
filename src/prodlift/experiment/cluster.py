"""Inference for randomized clusters."""

from collections.abc import Hashable
from dataclasses import replace
from itertools import combinations

import numpy as np
import pandas as pd

from ..core.contracts import Trial
from ..core.effect import Effect, Interval
from ..core.errors import DataProblem
from ..core.i18n import tr
from ..core.registry import method
from ..stats.linear import LinearFit, ols
from ..stats.resample import wild_cluster
from ._randomized import result, units


def _exact(y: np.ndarray, z: np.ndarray, c: np.ndarray, level: float) -> tuple[float, Interval]:
    # For each reassignment compare |a-b*tau| with |observed-tau|.
    # Since |b|<=1 each acceptance region contains the observed contrast.
    observed = float(y[z == 1].mean() - y[z == 0].mean())
    lows, highs = [], []
    hits = 0
    for group in combinations(range(int(c.max()) + 1), len(np.unique(c[z == 1]))):
        mask = np.isin(c, group)
        a = y[mask].mean() - y[~mask].mean()
        b = z[mask].mean() - z[~mask].mean()
        hits += int(abs(a) >= abs(observed) * (1 - 1e-12))
        if abs(b) == 1:
            lows.append(-np.inf)
            highs.append(np.inf)
        else:
            roots = ((observed - a) / (1 - b), (observed + a) / (1 + b))
            lows.append(min(roots))
            highs.append(max(roots))
    k = int((1 - level) * len(lows) + 1e-12)
    return hits / len(lows), Interval(observed, sorted(lows)[k], sorted(highs)[-1 - k])


def _wild(fit: LinearFit, e: Effect, seed: int, draws: int) -> tuple[float, Interval]:
    def p(x: float) -> float:
        return wild_cluster(fit, 1, null=x, draws=draws, rng=np.random.default_rng(seed)).pvalue

    value = e.absolute.value

    def bound(step: float) -> float:
        # Reuse identical Webb weights at each null for test inversion.
        for _ in range(20):
            if p(value + step) <= 1 - e.level:
                break
            step *= 2
        else:
            return float(np.copysign(np.inf, step))
        lo, hi = 0.0, step
        for _ in range(24):
            mid = (lo + hi) / 2
            if p(value + mid) > 1 - e.level:
                lo = mid
            else:
                hi = mid
        return value + hi

    width = e.absolute.high - value
    return p(0), Interval(value, bound(-width), bound(width))


@method(
    id="experiment.cluster",
    needs=Trial,
    designs=("random",),
    estimands=("ATE",),
    assumptions=("random_assignment", "no_interference", "independent_clusters"),
    references=("arXiv:2205.03285", "arXiv:1710.02926"),
    tier="certified",
    golden=("experiments.mean.effect_size",),
    coverage=("test_factorial.py::test_randomized",),
    inference="cluster",
)
def cluster(
    trial: Trial,
    *,
    metric: str,
    variant: Hashable | None = None,
    level: float = 0.95,
    seed: int = 0,
    draws: int = 9999,
) -> Effect:
    """Estimate unit-weighted OLS with CR1 and independent randomized clusters.

    Use t(G-1) from 30 clusters, invert restricted Webb tests for 6 to 29,
    and invert exact permutations under complete cluster randomization and
    constant additive effects below 6. Exact intervals may be unbounded.

    Examples
    --------
    >>> from prodlift import Mean
    >>> df=pd.DataFrame(dict(z=[0,0,1,1],c=range(4),y=[0,2,2,4]))
    >>> cluster(Trial(df,"z",0,(Mean("m","y"),),cluster="c"),metric="m").absolute.value
    2.0
    """
    rows, z, y = units(trial, metric, variant, level)
    key = trial.cluster
    if not key or trial.rows().groupby(key, observed=True)[trial.variant].nunique().max() > 1:
        raise DataProblem(tr("experiment.cluster"))
    if draws < 2:
        raise DataProblem(tr("experiment.draws"))
    c, labels = pd.factorize(rows[key])
    g = len(labels)
    fit = ols(y, np.column_stack([np.ones(len(z)), z]), cluster=c, vcov="cluster")
    e = result(
        trial,
        "cluster",
        metric,
        level,
        len(y),
        float(fit.coef[1]),
        float(np.sqrt(fit.cov[1, 1])),
        g - 1,
    )
    e = replace(e, n={**e.n, "clusters": g})
    if g >= 30:
        return e
    p, interval = _exact(y, z, c, level) if g < 6 else _wild(fit, e, seed, draws)
    return replace(
        e, absolute=interval, p_value=p, inference="permutation" if g < 6 else "wild_cluster"
    )
