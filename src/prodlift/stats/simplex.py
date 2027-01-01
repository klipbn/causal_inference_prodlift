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


def _spread(x: _Vector, w: _Vector) -> _Vector:
    """Return the least-norm convex weights with the same fitted combination.

    Many donor mixes can match a short history. An active set then stops at a
    vertex that depends on column order, whereas the most even mix does not.
    """
    fitted = x @ w
    gradient = x.T @ fitted
    # Columns off the optimal face have zero weight in every solution.
    face = np.flatnonzero(gradient - w @ gradient <= 1e-10)
    rows = np.vstack((x[:, face], np.ones(face.size)))
    _, s, basis = np.linalg.svd(rows, full_matrices=False)
    basis = basis[s > s[0] * max(rows.shape) * np.finfo(float).eps]
    if len(basis) == face.size:
        return w
    # The solution is max(0, basis' u). Solve for u by damped Newton steps.
    target = basis @ w[face]
    u = target.copy()
    z = (u @ basis).clip(min=0)
    gap = basis @ z - target
    for _ in range(100):
        size = float(np.abs(gap).max())
        if size <= 1e-14:
            break
        on = basis[:, z > 0]
        # Few active donors leave a singular matrix. Damping below rounding cannot fix it.
        damping = max(1e-3 * min(size, 1e-3), 1e-12)
        step = np.linalg.solve(on @ on.T + damping * np.eye(len(u)), gap)
        value, slope, rate = z @ z / 2 - target @ u, float(gap @ step), 1.0
        while True:
            trial = u - rate * step
            z = (trial @ basis).clip(min=0)
            gap = basis @ z - target
            # Near the solution the dual value changes by less than rounding.
            if np.abs(gap).max() <= size / 2 or rate < 1e-10:
                break
            if z @ z / 2 - target @ trial <= value - 1e-4 * rate * slope:
                break
            rate /= 2
        u = trial
    if np.abs(gap).max() > 1e-10:
        return w
    on = z > 0
    z[on] = np.linalg.lstsq(basis[:, on], target, rcond=None)[0].clip(min=0)
    result = np.zeros_like(w)
    result[face] = z / z.sum()
    return result


def _minimize(x: _Vector, unique: bool = True) -> _Vector:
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
            return _spread(x, w) if unique else w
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
    zero unless intercept is true. When several weightings fit equally well,
    return the one with the least squared norm, whatever the donor order.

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
    # A ridge makes the minimizer unique by itself.
    w = _minimize(x, unique=not ridge)
    residual = x @ w
    return SimplexFit(w, float(-means @ w), float(residual @ residual))
