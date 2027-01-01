"""Weighted binary logistic regression and nuisance probability estimation."""

import warnings
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import linprog
from scipy.special import expit

from prodlift.core.errors import DataProblem, diagnostic

__all__ = ["GlmFit", "Logit", "fit"]
_Array = NDArray[np.float64]


def _invalid(field: str) -> DataProblem:
    return DataProblem(diagnostic("data.invalid", field=field))


def _inputs(y: ArrayLike, X: ArrayLike, weights: ArrayLike | None) -> tuple[_Array, _Array, _Array]:
    a = np.asarray(X, dtype=float)
    b = np.asarray(y, dtype=float)
    w = np.ones_like(b) if weights is None else np.asarray(weights, dtype=float)
    if a.ndim != 2 or not a.size or not np.isfinite(a).all():
        raise _invalid("X")
    if b.shape != (len(a),) or not np.isin(b, [0, 1]).all():
        raise _invalid("y")
    if w.shape != b.shape or not np.isfinite(w).all() or w.min() < 0 or w.max() == 0:
        raise _invalid("weights")
    keep = w > 0
    return a[keep], b[keep], w[keep]


@dataclass(frozen=True)
class GlmFit:
    """Logistic coefficients in the original design coordinates."""

    coef: _Array

    def predict(self, X: ArrayLike) -> _Array:
        """Return the probability of class one for each design row."""
        a = np.asarray(X, dtype=float)
        if a.ndim != 2 or a.shape[1] != len(self.coef) or not np.isfinite(a).all():
            raise _invalid("X")
        return np.asarray(expit(np.sum(np.ascontiguousarray(a) * self.coef, axis=1)), dtype=float)


def _newton(x: _Array, y: _Array, w: _Array, penalty: _Array) -> _Array | None:
    beta = np.zeros(x.shape[1])
    signed = x * (2 * y - 1)[:, None]

    def loss(b: _Array, margins: _Array) -> float:
        return float(np.sum(w * np.logaddexp(0, -margins)) + 0.5 * np.sum(penalty * (b * b)))

    for _ in range(80):
        # Keep the reduction order independent of BLAS buffer alignment.
        margin = np.sum(signed * beta, axis=1)
        if not penalty.any() and np.all(margin > 0):
            return None
        residual = w * expit(-margin)
        score = np.sum(signed * residual[:, None], axis=0) - penalty * beta
        hessian = np.einsum(
            "ij,ik->jk", x, (residual * expit(margin))[:, None] * x, optimize=False
        ) + np.diag(penalty)
        step = np.linalg.lstsq(hessian, score, rcond=None)[0]
        if np.max(abs(step)) < 1e-11:
            return beta
        current = loss(beta, margin)
        while loss(beta + step, np.sum(signed * (beta + step), axis=1)) > current + 1e-14 * (
            1 + current
        ):
            step *= 0.5
            if np.max(abs(step)) < 1e-14:
                return None
        beta += step
    return None


def fit(y: ArrayLike, X: ArrayLike, *, weights: ArrayLike | None = None, l2: float = 0.0) -> GlmFit:
    """Fit independent Bernoulli responses with linear log odds.

    Include a constant in X for an intercept. Minimize summed weighted
    negative log likelihood plus l2/2 times squared standardized slopes.
    Separation raises a warning. Gaps near floating-point precision or
    solver tolerances may go undetected. If the solver fails, add a small
    ridge penalty including the intercept.

    Examples
    --------
    >>> fit([0,1], [[1],[1]]).predict([[1]]).tolist()
    [0.5]
    """
    a, b, w = _inputs(y, X, weights)
    if not np.isfinite(l2) or l2 < 0:
        raise _invalid("l2")
    return _solve(a, b, w, l2, report=True)


def _threshold_separates(x: _Array, y: _Array) -> bool:
    # Compare original values before centering or LP tolerances can erase a tiny gap.
    zero, one = x[y == 0], x[y == 1]
    return bool(
        np.any(zero.max(axis=0) < one.min(axis=0)) or np.any(one.max(axis=0) < zero.min(axis=0))
    )


def _separated(x: _Array, y: _Array, beta: _Array, l2: float, constants: NDArray[np.intp]) -> bool:
    signed = x * (2 * y - 1)[:, None]
    if np.all(signed @ beta > 0):
        return True
    if not l2:
        return False
    # Ridge can hide separation. Maximize the minimum signed margin with
    # bounded slopes and intercept. A fixed unit margin would require
    # enormous coefficients for narrow gaps. Verify strictness directly
    # because the LP feasibility tolerance can exceed the optimal margin.
    objective = np.zeros(x.shape[1] + 1)
    objective[-1] = -1
    result = linprog(
        objective,
        A_ub=np.column_stack((-signed, np.ones(len(y)))),
        b_ub=np.zeros(len(y)),
        bounds=(-1, 1),
        options={"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10},
    )
    if not result.success:
        return False
    direction = result.x[:-1].copy()
    if not constants.size:
        return bool(np.all(signed @ direction > 0))
    # The LP intercept can miss a narrow gap. Any threshold strictly
    # between the two projected classes gives a valid intercept.
    direction[constants] = 0
    projection = x @ direction
    return bool(projection[y == 0].max() < projection[y == 1].min())


def _solve(a: _Array, b: _Array, w: _Array, l2: float, *, report: bool) -> GlmFit:
    constants = np.flatnonzero((np.ptp(a, axis=0) == 0) & (a[0] != 0))
    center = np.zeros(a.shape[1])
    if constants.size:
        center = np.average(a, axis=0, weights=w)
        center[constants] = 0
    # Without a constant, centering would change the fitted model.
    z = a - center
    scale = np.sqrt(np.average(z * z, axis=0, weights=w))
    scale[scale == 0] = 1
    z /= scale
    penalty = np.full(a.shape[1], l2, dtype=float)
    penalty[constants] = 0
    beta = None if constants.size and np.all(b == b[0]) else _newton(z, b, w, penalty)
    if report and (
        beta is None
        or (constants.size and _threshold_separates(a, b))
        or _separated(z, b, beta, l2, constants)
    ):
        warnings.warn(diagnostic("logit.separation"), RuntimeWarning, stacklevel=3)
    if beta is None:
        beta = _newton(z, b, w, penalty + 1e-7 * w.sum())
        if beta is None:
            raise _invalid("X, weights")
    coef = beta / scale
    if constants.size:
        j = constants[0]
        coef[j] -= np.sum(center * coef) / a[0, j]
    return GlmFit(coef)


def _design(x: ArrayLike) -> _Array:
    a = np.asarray(x, dtype=float)
    if a.ndim != 2:
        raise _invalid("X")
    return np.column_stack((np.ones(len(a)), a))


class Logit:
    """Select positive ridge strength by deterministic stratified log loss.

    Assumes independent binary observations with linear log odds.
    An intercept is added automatically. As in fit, separation detection
    is limited by floating-point precision and solver tolerances.

    Examples
    --------
    >>> model = Logit().fit([[0],[1],[0],[1]], [0,1,1,0])
    >>> model.predict_proba([[1]]).tolist()
    [[0.5, 0.5]]
    """

    def __init__(self, penalties: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0, 100.0)) -> None:
        self.penalties = penalties

    def fit(self, X: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None) -> "Logit":
        """Choose the penalty on training folds and refit on all rows."""
        x, b, w = _inputs(y, _design(X), sample_weight)
        if not self.penalties or any(p <= 0 or not np.isfinite(p) for p in self.penalties):
            raise _invalid("penalties")
        candidates = sorted(self.penalties, reverse=True)
        k = min(5, int(min(b.sum(), len(b) - b.sum())))
        if k >= 2 and len(candidates) > 1:
            fold = np.empty(len(b), dtype=int)
            for label in (0, 1):
                rows = np.flatnonzero(b == label)
                fold[rows] = np.arange(len(rows)) % k
            losses = np.zeros(len(candidates))
            for i in range(k):
                test = fold == i
                for j, p in enumerate(candidates):
                    model = _solve(x[~test], b[~test], w[~test], p, report=False)
                    margin = (2 * b[test] - 1) * np.sum(x[test] * model.coef, axis=1)
                    losses[j] += np.sum(w[test] * np.logaddexp(0, -margin))
            self.l2_ = candidates[np.argmin(losses)]
        else:
            self.l2_ = candidates[0]
        self.model_ = _solve(x, b, w, self.l2_, report=True)
        return self

    def predict(self, X: ArrayLike) -> _Array:
        """Return class-one probabilities."""
        return self.model_.predict(_design(X))

    def predict_proba(self, X: ArrayLike) -> _Array:
        """Return probabilities in class order zero, one."""
        p = self.predict(X)
        return np.column_stack((1 - p, p))
