"""Coverage lost when treated or control clusters lack replication."""

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm
from scipy.stats import t as student

from ..core._panel import PanelArrays
from ..core.checks import Check
from ._cells import Float, Mask
from .aggregate import Codes, cluster_df


def _variances(shown: Float, free: Float) -> Float:
    """List equally likely values of a sum of independent variance estimates."""
    if not shown.sum():
        return np.zeros(1)
    # Satterthwaite matches the first two moments of the sum.
    df = shown.sum() ** 2 / np.sum(shown**2 / free)
    return np.asarray(shown.sum() * chi2.ppf((np.arange(100) + 0.5) / 100, df) / df)


def expected_coverage(sizes: Float, full: Float, seen: Float) -> float:
    """Predict the coverage of a 95% cluster interval from the design alone.

    Each of the sizes[j] equal clusters adds full[j] to the variance of the
    estimate. Its residual shows only seen[j], because the cluster also moves
    the mean it is compared with. The group with the noisiest variance keeps
    its exact distribution, the others are approximated together.
    """
    shown, free = sizes * seen, np.maximum(sizes - 1, 1)
    noisiest = np.arange(len(sizes)) == np.argmax(shown**2 / free)
    parts = (_variances(shown[m], free[m]) for m in (noisiest, ~noisiest))
    ratio = np.add.outer(*parts) / (sizes @ full)
    q = student.ppf(0.975, cluster_df(int(sizes.sum())))
    return float(np.mean(2 * norm.cdf(q * np.sqrt(ratio)) - 1))


def _check(rate: float, treated: float, control: float, dates: int = 1) -> tuple[Check, ...]:
    if rate >= 0.9:
        return ()
    # Below 70% the interval misses at least six times as often as it promises.
    bad = rate < 0.7
    params = {"treated": int(treated), "control": int(control), "dates": dates, "summary": True}
    threshold = 0.7 if bad else 0.9
    return (Check("did.few_clusters", "fail" if bad else "warn", bad, rate, threshold, params),)


def few_groups(a: PanelArrays, *groups: Mask, corrected: bool = False) -> tuple[Check, ...]:
    """Check a contrast of group means. The first group is the treated one."""
    sizes = np.array([len(pd.unique(a.clusters[g])) for g in groups], dtype=float)
    full = sizes**-2
    rate = expected_coverage(sizes, full, full * (1 if corrected else 1 - 1 / sizes))
    return _check(rate, sizes[0], sizes[1:].min())


def few_clusters(
    a: PanelArrays,
    onset: Codes,
    *,
    by_cohort: bool = False,
    precision: bool = False,
    never: bool = False,
) -> tuple[Check, ...]:
    """Check an average over launch dates, whose controls shrink as units launch.

    Noise is independent across clusters and periods. Treated clusters are
    compared with all exposed ones or, by_cohort, with their own launch date.
    Periods weigh by exposed clusters or, for regressions, by precision.
    """
    periods = len(a.periods)
    pairs = pd.DataFrame({"onset": onset, "cluster": a.clusters})[onset > 0].drop_duplicates()
    counts = pairs.groupby("onset").size()
    start, sizes = counts.index.to_numpy()[:, None], counts.to_numpy(dtype=float)
    on = start <= np.arange(periods)
    off = np.broadcast_to(start == periods, on.shape) if never else ~on
    treated, control = sizes @ on, sizes @ off
    use = (treated > 0) & (control > 0)
    if not use.any():
        return ()
    on, off, treated, control = on[:, use], off[:, use], treated[use], control[use]
    weight = treated * control / (treated + control) if precision else treated
    full = (weight / weight.sum() * (on / treated + off / control)) ** 2
    peers = np.where(on, sizes[:, None] if by_cohort else treated, control)
    rate = expected_coverage(sizes, full.sum(axis=1), (full * (1 - 1 / peers)).sum(axis=1))
    return _check(rate, treated.max(), control.min(), int(on.any(axis=1).sum()))
