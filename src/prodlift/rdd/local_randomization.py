"""Randomization inference in a symmetric score window."""

from itertools import combinations
from math import comb

import numpy as np
import pandas as pd

from ..core.contracts import CrossSection
from ..core.effect import Effect, Interval, decide_claim
from ..core.errors import DataProblem, NotIdentified
from ..core.i18n import tr
from ..core.registry import method
from ._local import Array


def _draws(d: Array, rng: np.random.Generator, reps: int) -> Array:
    """Enumerate small designs or add the observed assignment to random draws."""
    n, k = len(d), int(d.sum())
    if comb(n, k) <= reps + 1:
        idx = np.array(list(combinations(range(n), k)))
        draws = np.zeros((len(idx), n))
        np.put_along_axis(draws, idx, 1, axis=1)
    else:
        draws = np.empty((reps + 1, n))
        draws[0] = d
        rng.permuted(np.broadcast_to(d, (reps, n)), axis=1, out=draws[1:])
    return draws / k - (1 - draws) / (n - k)


def _window(x: Array, z: Array, rng: np.random.Generator, reps: int) -> tuple[float, pd.DataFrame]:
    """Grow nested windows until a baseline covariate fails balance."""
    if not z.shape[1]:
        raise DataProblem(tr("rdd.baseline"))
    rows = []
    best = None
    distances = np.sort(abs(x))
    for w in np.unique(np.r_[distances[9::10], distances[-1]]):
        keep = abs(x) <= w
        d = (x[keep] >= 0).astype(float)
        if min(d.sum(), len(d) - d.sum()) < 2:
            continue
        values = z[keep] - z[keep].mean(axis=0)
        observed = values[d == 1].mean(axis=0) - values[d == 0].mean(axis=0)
        perm = _draws(d, rng, reps) @ values
        prob = float(np.mean(abs(perm) >= abs(observed) * (1 - 1e-12), axis=0).min())
        rows.append((w, len(d), prob))
        if prob < 0.15:
            break
        best = float(w)
    if best is None:
        raise NotIdentified(tr("rdd.balance"))
    return best, pd.DataFrame(rows, columns=["window", "rows", "min_p"])


def _invert(y: Array, d: Array, weights: Array, level: float) -> tuple[Interval, float]:
    """Invert absolute differences under a constant additive shift."""
    y = y - y.mean()
    delta = float(y[d == 1].mean() - y[d == 0].mean())
    perm = weights @ y
    slope = weights @ d
    # Identity and complement tie for every null. Each other draw accepts
    # between the two roots of |delta-t| = |perm-slope*t|.
    active = abs(slope) < 1 - 1e-12
    prob = np.mean(~active | (abs(perm) >= abs(delta) * (1 - 1e-12)))
    rank = int(np.floor((1 - level) * len(weights) + 1e-12)) - int((~active).sum())
    lo, hi = -np.inf, np.inf
    if rank >= 0:
        a = (delta - perm[active]) / (1 - slope[active])
        b = (delta + perm[active]) / (1 + slope[active])
        lo = float(np.sort(np.minimum(a, b))[rank])
        hi = float(np.sort(np.maximum(a, b))[-rank - 1])
    return Interval(delta, lo, hi), float(prob)


def _validate(cs: CrossSection, window: float | None, reps: int, level: float) -> None:
    if not cs.running or not np.isfinite(cs.cutoff):
        raise DataProblem(tr("rdd.running"))
    if (
        cs.cluster
        or cs.weight
        or type(reps) is not int
        or reps < 1
        or not 0 < level < 1
        or window is not None
        and (type(window) not in (float, int) or not np.isfinite(window) or window <= 0)
    ):
        raise DataProblem(tr("rdd.window"))


@method(
    id="rdd.local_randomization",
    needs=CrossSection,
    estimands=("ITT",),
    designs=("threshold",),
    assumptions=("rdd.random",),
    references=("doi:10.1515/jci-2013-0010",),
    tier="validated",
    coverage=("test_rdd_extensions.py::test_threshold_inference",),
    inference="permutation",
)
def local_randomization(
    cs: CrossSection,
    *,
    window: float | None = None,
    reps: int = 999,
    level: float = 0.95,
    seed: int = 0,
) -> Effect:
    """Compare mean outcomes under as-if random assignment near the cutoff.

    Notes
    -----
    Following Cattaneo et al. (2014), fix the eligible count and permute
    labels. Invert two-sided tests under a constant additive effect.
    Supply a radius or use pre-treatment covariates to grow the window
    by ten observations (including ties) while every balance p >= .15.
    Balance selection is exploratory. Pre-specify a window for exact size.

    Examples
    --------
    >>> from prodlift import sim, rdd
    >>> rdd.local_randomization(sim.threshold().data, window=.1).estimand
    'ITT'
    """
    _validate(cs, window, reps, level)
    x = cs.data[cs.running].to_numpy(float) - cs.cutoff
    rng = np.random.default_rng(seed)
    tables = {}
    if window is None:
        if cs.outcome in cs.covariates or cs.treatment in cs.covariates:
            raise DataProblem(tr("rdd.baseline"))
        window, tables["balance"] = _window(
            x, cs.data[list(cs.covariates)].to_numpy(float), rng, reps
        )
    keep = abs(x) <= window
    d = (x[keep] >= 0).astype(float)
    if min(d.sum(), len(d) - d.sum()) < 1:
        raise NotIdentified(tr("rdd.balance"))
    weights = _draws(d, rng, reps)
    interval, prob = _invert(cs.data.loc[keep, cs.outcome].to_numpy(float), d, weights, level)
    checks = cs.issues()
    return Effect(
        "rdd.local_randomization",
        cs.outcome,
        "ITT",
        interval,
        p_value=prob,
        level=level,
        inference="permutation",
        n={"rows": len(d), "treated": int(d.sum())},
        claim=decide_claim("rdd.local_randomization", "threshold", checks),
        checks=checks,
        assumptions=("rdd.random",),
        tables=tables,
        meta={"window": window, "draws": len(weights)},
    )
