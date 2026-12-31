"""Rambachan and Roth (2023), conditional hybrid and fixed-length intervals."""

import numpy as np
from numpy.typing import NDArray
from scipy import stats
from scipy.optimize import minimize
from scipy.special import ndtr

from ..core.errors import NotIdentified
from ..core.i18n import tr
from ._cells import Float


def _vertices(sd: Float, h: int) -> Float:
    # Flow balance at every nuisance date leaves only opposite pairs
    # and paths from the baseline to the target in either direction.
    eye = np.eye(len(sd) // 2)
    path = eye[: h + 1].sum(0)
    g = np.vstack([np.hstack([eye, eye]), np.r_[path, path * 0], np.r_[path * 0, path]])
    return g / (g @ sd)[:, None]


def _accept(value: Float, cov: Float, lf: float, size: float) -> NDArray[np.bool_]:
    best = value.argmax(1)
    eta = value.max(1)
    var = cov.diagonal()[best]
    safe = np.where(var > 1e-14, var, 1.0)
    rho = cov[best] / safe[:, None]
    slope = 1 - rho
    rest = value - rho * eta[:, None]
    limits = rest / np.where(abs(slope) > 1e-9, slope, 1.0)
    lo = np.where(slope > 1e-9, limits, -np.inf).max(1)
    up = np.minimum(lf, np.where(slope < -1e-9, limits, np.inf).min(1))
    sd = np.sqrt(safe)
    # Compare survival probabilities directly to avoid inverse-tail rounding.
    tail = size * ndtr(-lo / sd) + (1 - size) * ndtr(-up / sd)
    return np.asarray(
        (eta <= 0) | ((eta <= lf) & (var > 1e-14) & (ndtr(-eta / sd) >= tail)), dtype=bool
    )


def relative(
    beta: Float, sigma: Float, pre: int, h: int, alpha: float, m: float
) -> tuple[float, float]:
    j = pre + h
    se = np.sqrt(sigma[j, j])
    steps = np.delete(np.diff(np.eye(len(beta) + 1), axis=0), pre, axis=1)
    radius = 20 * se + m * (h + 1) * np.max(abs(steps[:pre] @ beta))
    grid = beta[j] + np.linspace(-radius, radius, 4001)
    keep = np.zeros(len(grid), bool)
    kappa = alpha / 10
    rng = np.random.default_rng(0)
    for step in steps[:pre]:
        for sign in (1, -1):
            a = np.vstack([steps[pre:], -steps[pre:]]) - m * sign * step
            cov = a @ sigma @ a.T
            g = _vertices(np.sqrt(cov.diagonal()), h)
            noise = rng.multivariate_normal(np.zeros(len(a)), cov, 20000, method="svd")
            lf = np.quantile((noise @ g.T).max(1), 1 - kappa)
            value = ((a @ beta) - grid[:, None] * a[:, j]) @ g.T
            keep |= _accept(value, g @ cov @ g.T, lf, (alpha - kappa) / (1 - kappa))
    if not keep.any() or keep[0] or keep[-1]:
        raise NotIdentified(tr("did.honest.fit"))
    return float(grid[keep].min()), float(grid[keep].max())


def smoothness(
    beta: Float, sigma: Float, pre: int, horizon: int, alpha: float, ms: tuple[float, ...]
) -> list[tuple[float, float]]:
    post = len(beta) - pre
    target = np.eye(post)[horizon]
    time = np.r_[np.arange(-pre, 0), np.arange(1, post + 1)].astype(float)
    k = _kink_matrix(pre, post)
    scale = 1 / sigma.diagonal().mean()

    # Extrapolate the last pre-period slope for a feasible start.
    start = np.zeros(pre)
    start[-1] = horizon + 1.0
    v0 = np.r_[start, target]
    z0 = np.r_[start, np.abs(k @ v0)]

    matrix = np.hstack([k[:, :pre], -np.eye(len(k))])
    opposite = np.hstack([-k[:, :pre], -np.eye(len(k))])
    jac = np.vstack([-matrix, -opposite, np.r_[np.zeros(pre), -np.ones(len(k))]])
    constant = k[:, pre:] @ target
    trend = np.r_[time[:pre], np.zeros(len(k))]

    def solve(bound: float) -> tuple[Float, float, float]:
        rhs = np.r_[-constant, constant, bound]
        cons = [
            {"type": "eq", "fun": lambda z: trend @ z + horizon + 1, "jac": lambda z: trend},
            {"type": "ineq", "fun": lambda z: jac @ z + rhs, "jac": lambda z: jac},
        ]

        def gradient(z: Float) -> Float:
            return np.asarray(
                np.r_[2 * scale * sigma[:pre] @ np.r_[z[:pre], target], np.zeros(len(k))],
                dtype=float,
            )

        fit = minimize(
            lambda z: scale * np.r_[z[:pre], target] @ sigma @ np.r_[z[:pre], target],
            z0,
            jac=gradient,
            constraints=cons,
            method="SLSQP",
            options={"maxiter": 400, "ftol": 1e-12},
        )
        if not fit.success:
            raise NotIdentified(tr("did.honest.fit"))
        v = np.r_[fit.x[:pre], target]
        return v, float(np.sqrt(v @ sigma @ v)), float(np.abs(k @ v).sum())

    least = float(np.abs(k @ v0).sum())
    frontier = [solve(b) for b in np.linspace(least, least * 8, 60)] if any(ms) else []
    out = []
    for m in ms:
        choices = frontier if m else [solve(least * 1e3)]
        v, sd, bias = min(choices, key=lambda r: r[1] * _critical(m * r[2] / r[1], alpha))
        half = sd * _critical(m * bias / sd, alpha)
        out.append((float(v @ beta - half), float(v @ beta + half)))
    return out


def _critical(t: float, alpha: float) -> float:
    return float(np.sqrt(stats.ncx2.ppf(1 - alpha, 1, t * t)))


def _kink_matrix(pre: int, post: int) -> Float:
    ts = np.arange(-pre, post + 1)
    kinks = [
        np.where(ts > s, ts - s, 0) if s >= 0 else np.where(ts < s, s - ts, 0)
        for s in range(-pre + 1, post)
    ]
    k = np.delete(np.array(kinks, float), pre, axis=1)
    return k
