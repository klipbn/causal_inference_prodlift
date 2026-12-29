"""Simplex-constrained least squares for synthetic controls."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import nnls

from prodlift.core.errors import invalid_field

__all__ = ["SimplexFit", "solve"]

_Vector = NDArray[np.float64]


@dataclass(frozen=True)
class SimplexFit:
    """Donor weights, unpenalized offset and penalized residual sum of squares."""

    weights: _Vector
    intercept: float
    loss: float


def _minimize(x: _Vector) -> _Vector:
    """Minimize squared norm of a convex combination of columns."""
    k = x.shape[1]
    scale = float(np.abs(x).max())
    if scale == 0:
        return np.full(k, 1.0 / k)
    x = x / scale
    # The heavy row supplies only a warm start. Enforce the sum by eliminating
    # one coordinate on each face, avoiding squared condition numbers.
    try:
        w, _ = nnls(np.vstack((x, np.full(k, 1e3))), np.r_[np.zeros(len(x)), 1e3])
    except (RuntimeError, np.linalg.LinAlgError):
        w = np.eye(1, k)[0]
    w /= w.sum()
    active = w > 0
    for _ in range(10 * k):
        idx = np.flatnonzero(active)
        anchor, rest = idx[0], idx[1:]
        z = np.zeros(k)
        if rest.size:
            base = x[:, anchor]
            z[rest] = np.linalg.lstsq(x[:, rest] - base[:, None], -base, rcond=None)[0]
        z[anchor] = 1.0 - z.sum()
        negative = z < -1e-14
        if negative.any():
            # Stop at the first boundary to keep the iterate feasible.
            bad = np.flatnonzero(negative)
            steps = w[bad] / (w[bad] - z[bad])
            leaving = bad[steps.argmin()]
            w += steps.min() * (z - w)
            w[leaving] = 0
            w = w.clip(min=0)
            active[leaving] = False
            continue
        w = z.clip(min=0)
        w /= w.sum()
        gradient = x.T @ (x @ w)
        entering = gradient.argmin()
        if active[entering] or w @ gradient - gradient[entering] <= 1e-13:
            return w
        active[entering] = True
    raise np.linalg.LinAlgError("simplex KKT")


def solve(
    A: ArrayLike,
    b: ArrayLike,
    *,
    ridge: float = 0.0,
    intercept: bool = False,
    weights: ArrayLike | None = None,
) -> SimplexFit:
    """Fit a convex combination of donor columns to a target vector.

    Minimize sum_i weights_i (A_i w + c - b_i)^2 + ridge ||w||^2
    subject to w >= 0 and sum(w) = 1. Observation weights default to one
    and must be nonnegative with positive total. The offset c is fixed at
    zero unless intercept is true. Dependent donors may yield nonunique weights.

    Examples
    --------
    >>> solve([[1, 0]], [0.25]).weights.round(3).tolist()
    [0.25, 0.75]
    """
    a, y = np.asarray(A, dtype=float), np.asarray(b, dtype=float)
    if a.ndim != 2 or not a.size or not np.isfinite(a).all():
        raise invalid_field("A")
    if y.shape != (len(a),) or not np.isfinite(y).all():
        raise invalid_field("b")
    if ridge < 0 or not np.isfinite(ridge):
        raise invalid_field("ridge")
    v: _Vector = np.ones(len(a)) if weights is None else np.asarray(weights, dtype=float)
    if v.shape != y.shape or not np.isfinite(v).all() or (v < 0).any() or not (v > 0).any():
        raise invalid_field("weights")
    # Since sum(w)=1, subtracting the target from each donor is exact.
    x = a - y[:, None]
    means = np.einsum("i,ij->j", v / v.sum(), x) if intercept else np.zeros(a.shape[1])
    x = (x - means) * np.sqrt(v)[:, None]
    if ridge:
        x = np.vstack((x, np.sqrt(ridge) * np.eye(a.shape[1])))
    w = _minimize(x)
    residual = x @ w
    return SimplexFit(w, float(-means @ w), float(residual @ residual))
