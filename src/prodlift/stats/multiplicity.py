"""Familywise error and false discovery rate control."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from prodlift.core.errors import DataProblem, stats_message


def adjust(p: ArrayLike, method: str = "holm") -> NDArray[np.float64]:
    """Adjust valid marginal p-values for multiple testing.

    Holm (1979) controls FWER under arbitrary dependence. For FDR use
    Benjamini-Hochberg (1995) under independence or positive regression
    dependence and Benjamini-Yekutieli (2001) under arbitrary dependence.

    Examples
    --------
    >>> adjust([.01, .5]).tolist()
    [0.02, 0.5]
    """
    values = np.asarray(p, dtype=float)
    if (
        values.ndim != 1
        or not ((values >= 0) & (values <= 1)).all()
        or method not in ("holm", "bh", "by")
    ):
        raise DataProblem(stats_message("adjust"))
    order = values.argsort()
    n = values.size
    ranks = np.arange(1, n + 1)
    if method == "holm":
        corrected = np.maximum.accumulate(values[order] * (n + 1 - ranks))
    else:
        factor = (1 / ranks).sum() if method == "by" else 1.0
        scaled = values[order] * n * factor / ranks
        corrected = np.minimum.accumulate(scaled[::-1])[::-1]
    result = np.empty_like(values)
    result[order] = np.minimum(corrected, 1.0)
    return result


def romano_wolf(
    estimates: ArrayLike, influence: ArrayLike, *, draws: int, rng: np.random.Generator
) -> NDArray[np.float64]:
    """Compute two-sided Romano-Wolf (2005) stepdown p-values.

    Rows are independent centered unit contributions scaled so that
    influence.T @ influence estimates the covariance of estimates.
    Shared Gaussian multipliers preserve dependence across hypotheses.
    At each step compare against the maximum remaining absolute t statistic.

    Examples
    --------
    >>> romano_wolf([0], [[1], [-1]], draws=99, rng=np.random.default_rng(1))
    array([1.])
    """
    x = np.asarray(estimates, dtype=float)
    u = np.asarray(influence, dtype=float)
    if (
        x.ndim != 1
        or u.ndim != 2
        or u.shape[1] != x.size
        or not np.isfinite(x).all()
        or not np.isfinite(u).all()
        or draws < 1
    ):
        raise DataProblem(stats_message("influence"))
    # Change units per hypothesis before squaring the contributions.
    scale = np.max(np.abs(u), axis=0, initial=0.0)
    if (scale == 0).any():
        raise DataProblem(stats_message("influence"))
    u = u / scale
    se = np.linalg.norm(u, axis=0)
    with np.errstate(over="ignore"):
        t = np.abs(x) / scale / se
    order = (-t).argsort()
    standardized = (u / se)[:, order]
    counts = np.zeros(x.size, dtype=np.int64)
    batch = max(1, 1_000_000 // max(1, *u.shape))
    for start in range(0, draws, batch):
        weights = rng.standard_normal((min(batch, draws - start), len(u)))
        sample = np.abs(weights @ standardized)
        maxima = np.maximum.accumulate(sample[:, ::-1], axis=1)[:, ::-1]
        counts += (maxima >= t[order]).sum(axis=0)
    result = np.empty_like(x)
    result[order] = (1 + np.maximum.accumulate(counts)) / (draws + 1)
    return result
