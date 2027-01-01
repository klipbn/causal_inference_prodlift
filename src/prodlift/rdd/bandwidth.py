"""Regularized plug-in bandwidths for local polynomial RD."""

import numpy as np
import pandas as pd

from ..core.contracts import CrossSection
from ..core.errors import NotIdentified
from ..core.i18n import tr
from ._local import Array, kernel_weights, neighbors, projection


def _terms(
    x: Array,
    y: Array,
    w: Array,
    groups: Array | None,
    noise: Array | None,
    degree: int,
    v: int,
    c: float,
    d: float,
    kernel: str,
) -> tuple[float, float, float]:
    """Estimate the variance, signed bias and variance of the bias coefficient."""

    def fit(order: int, index: int, width: float) -> tuple[Array, float]:
        u = x / width
        op, res = projection(u, w * kernel_weights(u, kernel), order, y)
        row = op[index]
        if noise is not None:
            res = noise
        score = row * res
        if groups is not None:
            score = np.bincount(groups.astype(int), weights=score)
        return row, float(score @ score)

    main, var = fit(degree, v, c)
    pilot, pvar = fit(degree + 1, degree + 1, d)
    moment = (main @ (x / c) ** (degree + 1)) / d ** (degree + 1)
    return c * var, float(moment * (pilot @ y)), float(moment**2 * pvar)


def select(
    cs: CrossSection, p: int, kernel: str, inference: str, cer: bool, derivative: int = 0
) -> tuple[float, float]:
    """Minimize plug-in MSE recursively, then apply the CER rate if requested."""
    df = cs.data
    assert cs.running
    x = df[cs.running].to_numpy(float) - cs.cutoff
    y = df[cs.outcome].to_numpy(float)
    w = df[cs.weight].to_numpy(float) if cs.weight else np.ones_like(x)
    groups = pd.factorize(df[cs.cluster])[0] if inference == "cluster" and cs.cluster else None
    sides = []
    floor = 0.0
    for mask in (x < 0, x >= 0):
        idx = np.flatnonzero(mask & (w > 0))
        idx = idx[np.argsort(x[idx])]
        support = np.unique(abs(x[idx]))
        if len(support) < p + 4:
            raise NotIdentified(tr("rdd.support"))
        floor = max(floor, 1.01 * support[min(len(support), max(10, p + 4)) - 1])
        noise = neighbors(x[idx], y[idx] - y[idx].mean()) if inference == "nn" else None
        sides.append((x[idx], y[idx], w[idx], groups[idx] if groups is not None else None, noise))
    scale = min(np.std(x, ddof=1), np.ptp(np.percentile(x, [25, 75])) / 1.349)
    constant = {"triangular": 2.576, "uniform": 1.843, "epanechnikov": 2.34}[kernel]
    c = max(floor, constant * scale * len(x) ** (-0.2))
    upper = max(floor, float(abs(x).max()))
    # Estimate the highest derivative first, then the bias derivative and jump.
    d = b = upper
    for degree, v in [(p + 2, p + 2), (p + 1, p + 1), (p, derivative)]:
        left, right = [_terms(*s, degree, v, c, d, kernel) for s in sides]
        variance = (2 * v + 1) * (left[0] + right[0])
        squared = (right[1] - left[1]) ** 2
        # Stabilize derivative estimates when the two leading biases cancel.
        if degree < p + 2:
            squared += 3 * (left[2] + right[2])
        denom = 2 * (degree + 1 - v) * squared
        d = (
            float(np.clip((variance / denom) ** (1 / (2 * degree + 3)), floor, upper))
            if denom
            else upper
        )
        if degree == p + 1:
            b = d
    if cer:
        d *= len(x) ** (-p / ((2 * p + 3) * (p + 3)))
    return d, b


def ratio(p: int, kernel: str) -> float:
    """L2-optimal h/b from arXiv:1809.00236, Table 1, else equal widths."""
    if p <= 4 and kernel == "triangular":
        return (0.778, 0.850, 0.887, 0.909, 0.924)[p]
    if p <= 4 and kernel == "epanechnikov":
        return (0.846, 0.898, 0.924, 0.940, 0.950)[p]
    return 1.0
