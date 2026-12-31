"""State event study and honest intervals for the first treatment year."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize
from scipy.special import ndtr, ndtri


def event_study(folder: Path) -> tuple[np.ndarray, np.ndarray]:
    data = pd.read_csv(folder / "ehec.csv", encoding="utf-8", float_precision="round_trip")
    data = data[(data.year < 2016) & (data.yexp2 != 2015)]
    panel = data.pivot(index="stfips", columns="year", values="dins")
    years = np.arange(2008, 2016)
    y = panel[years].to_numpy()
    group = data.groupby("stfips").yexp2.first().loc[panel.index].eq(2014).to_numpy()
    states, periods = y.shape
    # Remove state means. The remaining columns span year and event effects.
    time = np.eye(periods)[:, 1:]
    event = np.eye(periods)[:, years != 2013]
    x = np.concatenate(
        [np.broadcast_to(time, (states, *time.shape)), group[:, None, None] * event], axis=2
    )
    x = (x - x.mean(axis=1, keepdims=True)).reshape(y.size, -1)
    outcome = (y - y.mean(axis=1, keepdims=True)).ravel()
    bread = np.linalg.inv(x.T @ x)
    beta = bread @ x.T @ outcome
    scores = (x * (outcome - x @ beta)[:, None]).reshape(states, periods, -1).sum(1)
    influence = scores @ bread
    cr1 = states / (states - 1) * (y.size - 1) / (y.size - x.shape[1])
    cov = cr1 * influence.T @ influence
    return beta[7:], cov[7:, 7:]


def intervals(beta: np.ndarray, cov: np.ndarray) -> list[float]:
    # GLS on five pre years and horizon zero, with a free treatment effect.
    design = np.column_stack(([-5, -4, -3, -2, -1, 1], np.eye(6)[-1]))
    precision_design = np.linalg.solve(cov[:6, :6], design)
    weights = precision_design @ np.linalg.solve(design.T @ precision_design, [0, 1])
    center = weights @ beta[:6]
    radius = ndtri(0.975) * np.sqrt(weights @ cov[:6, :6] @ weights)
    # Second differences through 2014, dropping the normalized 2013 column.
    d = np.delete(np.diff(np.eye(7), n=2, axis=0), 5, axis=1)
    curvature_cov = d @ cov[:6, :6] @ d.T

    def objective(x: np.ndarray) -> tuple[float, np.ndarray]:
        # x contains four free loadings and their absolute-value bounds.
        z = np.r_[x[:4], 1.0]
        bias = 0.01 * (1 + x[4:].sum())
        sd = np.sqrt(z @ curvature_cov @ z)
        t = bias / sd
        q = brentq(lambda u: ndtr(u - t) + ndtr(u + t) - 1.95, t, t + 3)
        dq = np.tanh(q * t)
        grad = (q - t * dq) * (curvature_cov @ z)[:4] / sd
        return 1000 * q * sd, 1000 * np.r_[grad, np.full(4, 0.01 * dq)]

    a = np.vstack([np.eye(4), -np.eye(4)])
    constraints = np.column_stack([a, np.abs(a)])
    fit = minimize(
        objective,
        np.zeros(8),
        jac=True,
        method="SLSQP",
        constraints={
            "type": "ineq",
            "fun": lambda x: constraints @ x,
            "jac": lambda x: constraints,
        },
        options={"ftol": 1e-11},
    )
    if not fit.success:
        raise RuntimeError(fit.message)
    free = fit.x[:4]
    mid = np.r_[free, 1.0] @ d @ beta[:6]
    half = objective(np.r_[free, abs(free)])[0] / 1000
    return [center - radius, center + radius, mid - half, mid + half]


def calculate(folder: Path) -> dict[str, list[float]]:
    beta, cov = event_study(folder)
    values = np.r_[intervals(beta, cov), beta, np.sqrt(cov.diagonal())]
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite result")
    return {"did.honest": values.tolist()}
