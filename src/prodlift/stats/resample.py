"""Resampling of independent units or clusters."""

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import TypeVar

import numpy as np
from numpy.typing import ArrayLike

from prodlift.core.errors import invalid_field
from prodlift.stats._linear_cov import Array, Codes, encode, nested, unidentified
from prodlift.stats.demean import absorb
from prodlift.stats.linear import LinearFit

__all__ = ["WildResult", "bootstrap", "permutation", "uniform_band", "wild_cluster"]

_T = TypeVar("_T")


def bootstrap(
    stat: Callable[[Codes], ArrayLike],
    n: int,
    *,
    clusters: ArrayLike | None = None,
    draws: int = 999,
    rng: np.random.Generator,
) -> Array:
    """Evaluate stat on indices of n iid rows or G independent clusters with replacement.

    Examples
    --------
    >>> bootstrap(np.mean, 4, draws=3, rng=np.random.default_rng(1)).shape
    (3,)
    """
    if n < 1 or draws < 1:
        raise invalid_field("n, draws")
    if clusters is None:
        return np.asarray([stat(rng.integers(n, size=n)) for _ in range(draws)], float)
    codes = encode(clusters, n)
    blocks = np.split(np.argsort(codes, kind="stable"), np.cumsum(np.bincount(codes))[:-1])
    count = len(blocks)
    return np.asarray(
        [
            stat(np.concatenate([blocks[i] for i in rng.integers(count, size=count)]))
            for _ in range(draws)
        ],
        float,
    )


def permutation(
    stat: Callable[[_T], float],
    assignments: Iterable[_T],
    observed: float,
    *,
    rng: np.random.Generator | None = None,
) -> float:
    """Two-sided tail for equiprobable assignments including the observed one.

    Above 10,000 possibilities use a uniform reservoir of 9,999 with a
    plus-one correction. Supply a finite iterable of stable assignment values.

    Examples
    --------
    >>> permutation(float, [-1,0,1,2], 2)
    0.25
    """
    if rng is None:
        rng = np.random.default_rng(0)
    pool: list[_T] = []
    sampled = False
    if isinstance(assignments, Sequence) and len(assignments) > 10000:
        sampled = True
        pool = [assignments[int(i)] for i in rng.choice(len(assignments), 9999, replace=False)]
    else:
        for i, a in enumerate(assignments):
            if i < 10000:
                pool.append(a)
                continue
            if i == 10000:
                sampled = True
                pool.pop(int(rng.integers(10000)))
            j = int(rng.integers(i + 1))
            if j < len(pool):
                pool[j] = a
    if not pool or not np.isfinite(observed):
        raise invalid_field("assignments, observed")
    values = np.asarray([stat(item) for item in pool], float)
    if not np.isfinite(values).all():
        raise invalid_field("stat")
    hits = int(np.count_nonzero(abs(values) >= abs(observed) * (1 - 1e-14)))
    return (hits + int(sampled)) / (len(pool) + int(sampled))


def uniform_band(
    influence: ArrayLike,
    estimates: ArrayLike,
    *,
    level: float,
    draws: int = 999,
    rng: np.random.Generator,
) -> tuple[Array, Array]:
    """Gaussian multiplier band for independent, centered row contributions.

    Use the level quantile of max_j |sum_i Z_i IF_ij| / ||IF_j||,
    with the same standard normal multiplier across each row.

    Examples
    --------
    >>> uniform_band([[0]], [1], level=.95, rng=np.random.default_rng(0))[0]
    array([1.])
    """
    x = np.asarray(influence, float)
    m = np.asarray(estimates, float)
    if (
        x.ndim != 2
        or not x.size
        or m.shape != (x.shape[1],)
        or not np.isfinite(x).all()
        or not np.isfinite(m).all()
    ):
        raise invalid_field("influence, estimates")
    if not 0 < level < 1 or draws < 1:
        raise invalid_field("level, draws")
    se = np.linalg.norm(x, axis=0)
    z = x / np.where(se == 0, 1, se)
    maxima = np.empty(draws)
    batch = max(1, 1000000 // max(x.shape))
    for start in range(0, draws, batch):
        part = maxima[start : start + batch]
        part[:] = abs(rng.normal(size=(len(part), len(x))) @ z).max(axis=1)
    width = se * np.quantile(maxima, level)
    return m - width, m + width


@dataclass(frozen=True)
class WildResult:
    """Signed CR1 statistic and two-sided restricted bootstrap probability."""

    statistic: float
    pvalue: float


def _scores(fit: LinearFit, g: Codes, index: int, u: Array, a: Array) -> tuple[Array, Array]:
    """Re-fit shocks using the linear response map, then aggregate CR1 scores."""
    row = fit.mapping[index]
    groups = a.shape[1]
    if groups > len(u) // 2 or any(not nested(f, g) for f in fit.absorbed):
        shocks = u[:, None] * a[:, g].T
        if fit.absorbed:
            shocks = absorb(shocks, fit.absorbed, fit.weights)
        change = fit.mapping @ shocks
        scores = np.zeros((groups, len(a)))
        np.add.at(scores, g, row[:, None] * (shocks - fit.X @ change))
        return change[index], scores.T

    # For nested effects, within projection commutes with cluster multipliers.
    response = np.zeros((groups, len(fit.coef)))
    projection = np.zeros_like(response)
    np.add.at(response, g, fit.mapping.T * u[:, None])
    np.add.at(projection, g, row[:, None] * fit.X)
    delta = a @ response
    return delta[:, index], a * response[:, index] - delta @ projection.T


def wild_cluster(
    fit: LinearFit,
    index: int,
    *,
    null: float = 0.0,
    draws: int = 9999,
    dist: str = "webb",
    rng: np.random.Generator,
) -> WildResult:
    """Restricted wild cluster bootstrap-t for one-way clustered least squares.

    Independent clusters, fixed design and exogenous errors are required.
    Impose beta_j=null by the restricted least squares projection, then
    studentize each draw with CR1 (MacKinnon et al., arXiv:2205.03285).

    Examples
    --------
    >>> from prodlift.stats.linear import ols
    >>> fit = ols(np.arange(8.),np.ones(8),cluster=np.arange(8),vcov="cluster")
    >>> wild_cluster(fit,0,null=3.5,rng=np.random.default_rng(0)).pvalue
    1.0
    """
    g = fit.cluster
    if g is None or not 0 <= index < len(fit.coef) or not np.isfinite(null) or draws < 1:
        raise invalid_field("cluster, index, null, draws")
    if dist == "webb":
        positive = np.sqrt([0.5, 1, 1.5])
        support = np.r_[-positive[::-1], positive]
    elif dist == "rademacher":
        support = np.array([-1.0, 1.0])
    else:
        raise invalid_field("dist")
    groups = int(np.max(g)) + 1
    n = fit.nobs
    correction = groups / (groups - 1) * (n - 1) / (n - fit.k)
    se = np.linalg.norm(np.bincount(g, fit.influence[:, index])) * np.sqrt(correction)
    if not se > 0:
        raise unidentified()
    difference = fit.coef[index] - null
    t = float(difference / se)
    if abs(t) <= 16 * np.finfo(float).eps:
        return WildResult(t, 1.0)
    u = fit.resid + fit.X @ (fit.bread[:, index] * (difference / fit.bread[index, index]))
    hits = 0
    batch = max(1, 1000000 // n)
    for start in range(0, draws, batch):
        a = np.asarray(rng.choice(support, (min(batch, draws - start), groups)), float)
        change, scores = _scores(fit, g, index, u, a)
        errors = np.linalg.norm(scores, axis=1) * np.sqrt(correction)
        hits += int(np.count_nonzero(abs(change) >= abs(t) * (1 - 1e-12) * errors))
    return WildResult(t, hits / draws)
