"""Weighted fixed effects by accelerated alternating projections."""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from prodlift.core.errors import _data_problem

_Vector = NDArray[np.float64]
_Group = tuple[NDArray[np.intp], _Vector]


def _encode(group: ArrayLike, n: int, weights: _Vector | None) -> _Group:
    labels = np.asarray(group)
    if labels.shape != (n,):
        raise _data_problem("data.invalid", field="groups")
    codes = np.asarray(pd.factorize(labels)[0], dtype=np.intp)
    if codes.min() < 0:
        raise _data_problem("data.invalid", field="groups")
    mass = np.bincount(codes, weights=weights).astype(float, copy=False)
    return codes, mass


def _mean(x: _Vector, group: _Group, weights: _Vector | None) -> _Vector:
    codes, mass = group
    return np.bincount(codes, x if weights is None else x * weights) / mass


def _center(x: _Vector, group: _Group, weights: _Vector | None) -> None:
    x -= _mean(x, group, weights)[group[0]]


def _solve(x: _Vector, groups: list[_Group], weights: _Vector | None, tol: float) -> None:
    first, *rest = groups
    # Remove a common offset before summation to limit cancellation.
    x -= x[0]
    _center(x, first, weights)
    if not rest:
        return
    # Scale each column separately so CG energies stay in range even for
    # tiny inputs. Use within-group variation to ignore additive offsets.
    scale = float(np.max(np.abs(x)))
    if scale == 0:
        return
    x /= scale
    threshold = tol * float(np.mean(np.abs(x)))
    # Restore orthogonality if scaling amplified first-pass rounding errors.
    _center(x, first, weights)
    # Eliminate the largest dummy block exactly. For the remaining dummies D
    # solve D' W M_first D b = D' W M_first x by preconditioned CG.
    # Dividing by each group's mass turns gradients into group means.
    previous = 0.0
    directions: list[_Vector] = []
    for _ in range(10000):
        means = [_mean(x, g, weights) for g in rest]
        if all(np.max(np.abs(m)) <= threshold for m in means):
            x *= scale
            return
        energy = sum(float(np.sum(m * m * g[1])) for m, g in zip(means, rest))
        if previous:
            for p, m in zip(directions, means):
                p *= energy / previous
                p += m
        else:
            directions = means
        step = directions[0][rest[0][0]]
        for p, g in zip(directions[1:], rest[1:]):
            step += p[g[0]]
        _center(step, first, weights)
        norm = (
            np.einsum("i,i->", step, step)
            if weights is None
            else np.einsum("i,i,i->", step, step, weights)
        )
        if not norm > 0:
            break
        step *= energy / norm
        x -= step
        previous = energy
    raise _data_problem("stats.absorb.convergence")


def absorb(
    values: ArrayLike,
    groups: Sequence[ArrayLike],
    weights: ArrayLike | None = None,
    *,
    tol: float = 1e-10,
) -> _Vector:
    """Remove additive categorical effects from each column.

    Parameters
    ----------
    values : array_like
        Finite vector or matrix with observations in rows.
    groups : sequence of array_like
        One complete label vector per effect. Singleton rows are retained.
    weights : array_like, optional
        Positive observation weights W, uniform by default.
    tol : float
        Tolerance for weighted group means relative to the column's mean
        absolute residual after removing the largest factor.

    Returns
    -------
    numpy.ndarray
        Residuals of min ||W^(1/2) (values - D b)||² for dummy matrix D,
        with the input shape. Conjugate gradients accelerate the alternating
        projections between the largest factor and the remaining factors.

    Examples
    --------
    >>> absorb([1, 3, 8], ([0, 0, 1],))
    array([-1.,  1.,  0.])
    """
    result = np.array(values, dtype=float, order="F", copy=True)
    if result.ndim not in (1, 2) or not np.isfinite(result).all():
        raise _data_problem("data.invalid", field="values")
    if not np.isfinite(tol) or tol <= 0:
        raise _data_problem("data.invalid", field="tol")
    n = len(result)
    w = None if weights is None else np.asarray(weights, dtype=float)
    if w is not None and (w.shape != (n,) or not np.isfinite(w).all() or np.any(w <= 0)):
        raise _data_problem("data.invalid", field="weights")
    if not n or not len(groups):
        return result
    encoded = [_encode(group, n, w) for group in groups]
    encoded.sort(key=lambda g: len(g[1]), reverse=True)
    for column in result.reshape(n, -1).T:
        _solve(column, encoded, w, tol)
    return result
