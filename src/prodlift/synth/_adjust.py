"""Shared fitting and diagnostics for adjusted controls."""

from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from ..core.checks import Check
from ..core.contracts import Panel
from ..core.effect import Effect, Interval, decide_claim
from ..core.errors import NotIdentified, invalid_field
from ..core.i18n import tr
from ._fit import Fit, Float


def reweight(f: Fit, w: Float) -> Fit:
    """Evaluate affine weights without turning common levels into tiny gaps."""
    y = f.arrays.Y[f.donors]
    # The weights sum to one. Centering preserves a constant donor path exactly.
    return replace(f, weights=w, counterfactual=y[0] + w @ (y - y[0]))


def estimate(
    panel: Panel, name: str, assumptions: tuple[str, ...], fits: list[Fit], **meta: float
) -> Effect:
    paths = []
    weights = []
    for f in fits:
        a, i = f.arrays, f.target
        paths.append(
            pd.DataFrame(
                {
                    "unit": a.units[i],
                    "time": a.periods,
                    "observed": a.Y[i],
                    "counterfactual": f.counterfactual,
                    "gap": f.gap,
                    "pre": f.pre,
                    "post": f.post,
                    "launch": a.launch[i],
                }
            )
        )
        weights.append(
            pd.DataFrame({"target": a.units[i], "unit": a.units[f.donors], "weight": f.weights})
        )
    path = pd.concat(paths, ignore_index=True)
    post = path.loc[path.post]
    w = np.concatenate([f.arrays.weights[f.target, f.post] for f in fits])
    return Effect(
        name,
        panel.outcome,
        "ATT",
        Interval(float(np.average(post.gap, weights=w)), np.nan, np.nan),
        observed=float(np.average(post.observed, weights=w)),
        counterfactual=float(np.average(post.counterfactual, weights=w)),
        claim=decide_claim(name, "staged" if len(fits) > 1 else "single_event", ()),
        inference="none",
        assumptions=assumptions,
        tables={"path": path, "weights": pd.concat(weights, ignore_index=True)},
        meta={**meta, "min_p_value": None},
        checks=(Check("lr.none", "warn", params={"summary": True}),),
        n={"treated": len(fits), "donors": len(fits[0].donors)},
    )


def history(f: Fit) -> Float:
    a = f.arrays
    return (a.Y[f.donors][:, f.pre] - a.Y[f.target, f.pre]) * np.sqrt(a.weights[f.target, f.pre])


def tune(
    x: Float, value: str | float, grid: list[float], fit: Callable[[Float, float], Float]
) -> float:
    if value != "cv":
        if not isinstance(value, (int, float)) or not np.isfinite(value) or value < 0:
            raise invalid_field("regularization")
        return float(value)
    if x.shape[-1] < 2:
        raise invalid_field("cv")

    def score(v: float) -> float:
        return sum(
            float(np.mean(np.sum(fit(np.delete(x, j, axis=-1), v) * x[..., j], axis=-1) ** 2))
            for j in range(x.shape[-1])
        )

    scores = np.array([score(v) for v in grid])
    # Exact folds make every value score alike. Rounding must not pick among them.
    tied = scores <= scores.min() + 1e-10 * float(np.mean(x * x))
    return grid[int(tied.argmax())]


def optimize(start: Float, objective: Callable[[Float], tuple[float, Float]]) -> Float:
    k, n = start.shape

    def fun(w: Float) -> tuple[float, Float]:
        loss, grad = objective(w.reshape(k, n))
        return loss, grad.ravel()

    constraint = np.repeat(np.eye(k), n, axis=1)
    res = minimize(
        fun,
        start.ravel(),
        jac=True,
        method="SLSQP",
        bounds=[(0, 1)] * start.size,
        constraints={
            "type": "eq",
            "fun": lambda w: constraint @ w - 1,
            "jac": lambda w: constraint,
        },
        options={"ftol": 1e-13, "maxiter": 500},
    )
    if not res.success:
        raise NotIdentified(tr("sc.optimization"))
    return np.asarray(res.x).reshape(k, n)
