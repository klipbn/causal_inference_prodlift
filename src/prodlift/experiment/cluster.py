"""Inference for randomized clusters."""

from collections.abc import Hashable
from dataclasses import replace
from fractions import Fraction
from itertools import combinations
from math import comb, fsum
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.special import stdtr, stdtrit

from ..core._split import InsufficientClusters, cluster_issue
from ..core.checks import Check
from ..core.contracts import Ratio, Trial
from ..core.effect import Effect, Interval
from ..core.errors import DataProblem
from ..core.i18n import tr
from ..core.registry import method
from ..stats.linear import LinearFit, ols
from ..stats.resample import wild_cluster
from ._common import metric_for, skew_check, treatment
from ._randomized import result, units


class _Arm(NamedTuple):
    """Estimate of one arm with the contribution and the size of each cluster."""

    value: Fraction
    scores: np.ndarray
    shares: np.ndarray

    @property
    def clusters(self) -> float:
        """Count the equal clusters that would average noise as well as these."""
        return float(1 / np.sum(self.shares**2))


def _exact(y: np.ndarray, z: np.ndarray, c: np.ndarray, level: float) -> tuple[float, Interval]:
    # For each reassignment compare |a-b*tau| with |observed-tau|.
    # Since |b|<=1 each acceptance region contains the observed contrast.
    sums, counts = _totals(y, np.ones_like(y), c)
    treated = tuple(np.unique(c[z == 1]).tolist())
    assignments = [count if i in treated else 0 for i, count in enumerate(counts)]

    def contrast(totals: list[int], group: tuple[int, ...]) -> Fraction:
        part = sum(totals[i] for i in group)
        mass = sum(counts[i] for i in group)
        return Fraction(part, mass) - Fraction(sum(totals) - part, sum(counts) - mass)

    observed = contrast(sums, treated)
    lows, highs = [], []
    hits = 0
    for group in combinations(range(len(counts)), len(treated)):
        a = contrast(sums, group)
        b = contrast(assignments, group)
        hits += int(abs(a) >= abs(observed))
        if abs(b) == 1:
            lows.append(-np.inf)
            highs.append(np.inf)
        else:
            roots = ((observed - a) / (1 - b), (observed + a) / (1 + b))
            lows.append(float(min(roots)))
            highs.append(float(max(roots)))
    k = int((1 - level) * len(lows) + 1e-12)
    return hits / len(lows), Interval(float(observed), sorted(lows)[k], sorted(highs)[-1 - k])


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
    estimands=("ATE", "ratio_difference"),
    assumptions=("random_assignment", "no_interference", "independent_clusters"),
    references=("arXiv:2205.03285", "arXiv:1710.02926", "arXiv:1803.06336"),
    tier="certified",
    golden=("experiments.mean.effect_size", "experiments.ratio.effect_size"),
    coverage=(
        "test_factorial.py::test_randomized",
        "test_factorial.py::test_cluster_ratio",
        "test_factorial.py::test_small_arm",
        "test_stress.py::test_stress",
        "test_stress.py::test_wild_unequal",
    ),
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
    """Compare means or ratios of sums across independent randomized clusters.

    Ratios use delta scores with CR1 and t(G-1) for positive denominators,
    at least 30 clusters overall and at least two per arm. For means, fit
    unit-weighted OLS with CR1 and
    use t(G-1) from 30 clusters, invert restricted Webb tests for 6 to 29,
    and invert exact permutations under complete cluster randomization and
    constant additive effects below 6. Exact intervals may be unbounded.
    When one arm has so few clusters that CR1 would cover less than 94%,
    means and ratios use the Bell-McCaffrey variance (CR2) with its degrees
    of freedom. For equal clusters this is Welch's test on cluster means.
    For 6 to 29 unequal clusters Webb alone can overreject. With at most
    10,000 assignments, also require rejection by the exact test under
    complete cluster randomization and constant additive effects. Return
    the larger p-value and interval hull. Above this limit the Webb
    result is exploratory only.

    Examples
    --------
    >>> from prodlift import Mean
    >>> df=pd.DataFrame(dict(z=[0,0,1,1],c=range(4),y=[0,2,2,4]))
    >>> cluster(Trial(df,"z",0,(Mean("m","y"),),cluster="c"),metric="m").absolute.value
    2.0
    """
    if any(m.name == metric and isinstance(m, Ratio) for m in trial.metrics):
        return _cluster_ratio(trial, metric=metric, variant=variant, level=level)
    rows, z, y = units(trial, metric, variant, level)
    key = trial.cluster
    if not key or trial.rows().groupby(key, observed=True)[trial.variant].nunique().max() > 1:
        raise DataProblem(tr("experiment.cluster"))
    if reason := cluster_issue(trial, rows, ratio=False):
        raise InsufficientClusters(reason)
    if draws < 2:
        raise DataProblem(tr("experiment.draws"))
    c, labels = pd.factorize(rows[key])
    g = len(labels)
    arms = _arms(y, np.ones_like(y), z.astype(bool), c)
    if g >= 30:
        return _large_sample(trial, metric, level, len(y), g, arms)
    e = result(trial, "cluster", metric, level, len(y), *_cr1(arms, len(y), g), g - 1)
    return _small_sample(replace(e, n={**e.n, "clusters": g}), y, z, c, g, level, seed, draws)


def _guard(wild: Effect, y: np.ndarray, z: np.ndarray, c: np.ndarray, g: int) -> Effect:
    treated = len(np.unique(c[z == 1]))
    total = comb(g, treated)
    checks = (*wild.checks, Check("experiment.wild_unequal", "warn", params={"summary": True}))
    if total > 10_000:
        failure = Check("experiment.wild_limit", "fail", critical=True, params={"summary": True})
        return replace(wild, checks=(*checks, failure))
    # Complementary assignments always tie in a balanced two-sided test.
    floor = (2 if 2 * treated == g else 1) / total
    p, exact = _exact(y, z, c, wild.level)
    w = wild.absolute
    assert wild.p_value is not None
    note = Check("experiment.wild_exact", "warn", params={"summary": True, "min_p": floor})
    return replace(
        wild,
        absolute=Interval(w.value, min(w.low, exact.low), max(w.high, exact.high)),
        p_value=max(wild.p_value, p),
        inference="wild_cluster_permutation",
        checks=(*checks, note),
        assumptions=(
            *wild.assumptions,
            "complete_cluster_randomization",
            "constant_additive_effect",
        ),
        meta={
            **wild.meta,
            "min_p_value": floor,
            "wild_low": w.low,
            "wild_high": w.high,
            "wild_p": wild.p_value,
        },
    )


def _cluster_ratio(
    trial: Trial,
    *,
    metric: str,
    variant: Hashable | None = None,
    level: float = 0.95,
) -> Effect:
    """Compare ratios of sums across independent randomized clusters.

    For each arm sum (Y - R D) / sum(D) within clusters, then sum squared
    cluster scores with CR1 and use t(G-1). Requires positive denominators
    and at least 30 clusters overall with replication in both arms.

    Examples
    --------
    >>> c = np.arange(40)
    >>> df = pd.DataFrame(dict(c=c,z=c%2,y=c,d=2))
    >>> t = Trial(df,"z",0,(Ratio("r","y","d"),),cluster="c")
    >>> cluster(t,metric="r").absolute.value
    0.5
    """
    m = metric_for(trial, metric, Ratio)
    arm = treatment(trial, variant, level)
    key = trial.cluster
    if not key:
        raise DataProblem(tr("experiment.cluster"))
    rows = trial.rows()
    rows = rows[rows[trial.variant].isin([trial.control, arm])]
    c, labels = pd.factorize(rows[key])
    g, n = len(labels), len(rows)
    z = (rows[trial.variant] == arm).to_numpy(dtype=bool)
    if reason := cluster_issue(trial, rows, ratio=True):
        raise InsufficientClusters(reason)
    y = rows[m.numerator].to_numpy(dtype=float)
    d = rows[m.denominator].to_numpy(dtype=float)
    e = _large_sample(trial, metric, level, n, g, _arms(y, d, z, c))
    return replace(
        e,
        estimand="ratio_difference",
        inference="cluster_delta" if e.inference == "cluster" else e.inference,
        assumptions=(*e.assumptions, "positive_denominator"),
    )


def _arms(y: np.ndarray, d: np.ndarray, z: np.ndarray, c: np.ndarray) -> tuple[_Arm, _Arm]:
    # For D=1 the ratio scores are exactly the two-arm OLS cluster scores.
    return _ratio_arm(y[z], d[z], c[z]), _ratio_arm(y[~z], d[~z], c[~z])


def _cr1(arms: tuple[_Arm, _Arm], n: int, g: int) -> tuple[float, float]:
    """Return the contrast and its cluster-robust standard error."""
    treated, control = arms
    variance = sum(fsum(s * s for s in arm.scores.tolist()) for arm in arms)
    if variance == 0:
        raise InsufficientClusters("cluster_variance")
    correction = g / (g - 1) * (n - 1) / (n - 2)
    return float(treated.value - control.value), float(np.sqrt(correction * variance))


def _cr1_coverage(arms: tuple[_Arm, _Arm], g: int) -> float:
    """Predict the coverage of a 95% CR1 interval from cluster sizes alone.

    Residuals of k clusters show 1 - 1/k of their variance. Satterthwaite's
    degrees of freedom describe how noisy the sum over the arms is.
    """
    k = np.array([arm.clusters for arm in arms])
    full = float(np.sum(1 / k))
    shown = full - float(np.sum(1 / k**2))
    df = full**2 / float(np.sum(1 / (k**2 * (k - 1))))
    q = -float(stdtrit(g - 1, 0.025))
    return float(2 * stdtr(df, q * np.sqrt(g / (g - 1) * shown / full)) - 1)


def _cr2(arm: _Arm) -> tuple[float, float]:
    """Return the Bell-McCaffrey variance of an arm and its degrees of freedom."""
    h = np.sort(arm.shares)
    pull = h**2 / (1 - h)
    # Running sums add products of different clusters without cancellation.
    pairs = float(np.sum(pull[1:] * np.cumsum(pull)[:-1]))
    variance = fsum((arm.scores**2 / (1 - arm.shares)).tolist())
    return variance, 1 / (float(np.sum(h**2)) + 2 * pairs)


def _large_sample(
    trial: Trial, metric: str, level: float, n: int, g: int, arms: tuple[_Arm, _Arm]
) -> Effect:
    """Use CR1 with t(G-1) unless an arm has too few clusters for it."""
    value, se = _cr1(arms, n, g)
    checks = skew_check(
        [(sign, arm.scores * len(arm.scores)) for sign, arm in zip((1.0, -1.0), arms, strict=True)],
        "experiment.skew_clusters",
    )
    if _cr1_coverage(arms, g) >= 0.94:
        e = result(trial, "cluster", metric, level, n, value, se, g - 1, checks)
    else:
        (v, f), (w, h) = (_cr2(arm) for arm in arms)
        df = (v + w) ** 2 / (v**2 / f + w**2 / h)
        checks += _few_check(arms)
        e = result(trial, "cluster", metric, level, n, value, float(np.sqrt(v + w)), df, checks)
        e = replace(e, inference="cluster_welch")
    return replace(e, n={**e.n, "clusters": g})


def _few_check(arms: tuple[_Arm, _Arm]) -> tuple[Check, ...]:
    """Warn where simulated 95% intervals covered less than 93% even with CR2."""
    k = min(arm.clusters for arm in arms)
    if k >= 4:
        return ()
    treated, control = (len(arm.scores) for arm in arms)
    params = {"clusters": k, "treated": treated, "control": control, "summary": True}
    rate = 0.92 if k >= 3 else 0.87
    return (Check("experiment.few_clusters", "warn", False, rate, 0.93, params),)


def _totals(y: np.ndarray, d: np.ndarray, c: np.ndarray) -> tuple[list[int], list[int]]:
    # All binary64 inputs are integers in units of a common power of two.
    # Keep cross-products exact even for rates like 1/49 or a large common shift.
    bits = max(0, 53 - min(int(np.frexp(x)[1].min()) for x in (y, d)))

    def totals(x: np.ndarray) -> list[int]:
        sums = [0] * (int(c.max()) + 1)
        for group, value in zip(c.tolist(), x.tolist(), strict=True):
            num, den = value.as_integer_ratio()
            sums[group] += num << (bits + 1 - den.bit_length())
        return sums

    return totals(y), totals(d)


def _ratio_arm(y: np.ndarray, d: np.ndarray, c: np.ndarray) -> _Arm:
    ys, ds = _totals(y, d, np.unique(c, return_inverse=True)[1])
    num, den = sum(ys), sum(ds)
    scale = den * den
    scores = [(a * den - b * num) / scale for a, b in zip(ys, ds, strict=True)]
    return _Arm(Fraction(num, den), np.array(scores), np.array([b / den for b in ds]))


def _small_sample(
    e: Effect,
    y: np.ndarray,
    z: np.ndarray,
    c: np.ndarray,
    g: int,
    level: float,
    seed: int,
    draws: int,
) -> Effect:
    if g < 6:
        p, interval = _exact(y, z, c, level)
    else:
        # Repeating centered cluster means preserves scores for Webb weights.
        sums, counts = _totals(y, np.ones_like(y), c)
        means = [Fraction(a, b) for a, b in zip(sums, counts, strict=True)]
        centered = np.array([float(m - means[0]) for m in means])[c]
        fit = ols(centered, np.column_stack([np.ones(len(z)), z]), cluster=c, vcov="cluster")
        p, interval = _wild(fit, e, seed, draws)
        if min(counts) != max(counts):
            wild = replace(e, absolute=interval, p_value=p, inference="wild_cluster")
            return _guard(wild, y, z, c, g)
    return replace(
        e, absolute=interval, p_value=p, inference="permutation" if g < 6 else "wild_cluster"
    )
