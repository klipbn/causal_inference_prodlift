from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import t

from prodlift.core.checks import Check
from prodlift.core.contracts import Series
from prodlift.core.effect import Effect, Interval
from prodlift.core.errors import invalid_data
from prodlift.core.registry import lookup


def flat_history(y: np.ndarray, n: int) -> bool:
    """Compare the historical range at the precision of the series scale."""
    return n > 0 and bool(np.ptp(y[:n]) <= 8 * np.finfo(float).eps * abs(y[0]))


def varying(x: np.ndarray, n: int) -> np.ndarray:
    """Keep only predictors with identifiable variation at this origin."""
    return x[:, [j for j in range(x.shape[1]) if not flat_history(x[:, j], n)]]


def estimate(s: Series, run: Callable[..., Effect]) -> Effect:
    n = int((s.data[s.time] < s.start).sum())
    if n >= len(s.data) or s.outcome in s.controls:
        raise invalid_data("start, controls")

    usable = any(not flat_history(s.data[c].to_numpy(float), n) for c in s.controls)

    def one(name: str) -> Effect:
        # A shifted sibling must not contaminate the control's forecast.
        cols = list(s.controls) if name == s.outcome else []
        return run(s.data[name].to_numpy(float), s.data[cols].to_numpy(float), n)

    e = one(s.outcome)
    mode, _, lag = e.inference.partition(":")
    checks = [Check("series." + mode, "pass", statistic=0.0, params={"summary": True, "lag": lag})]
    for c in s.controls:
        test = one(c)
        statistic = test.absolute.value
        warn = test.absolute.low > 0 or test.absolute.high < 0
        checks.append(
            Check(
                "series.shift" if warn else "series.stable",
                "warn" if warn else "pass",
                statistic=statistic,
                params={"control": c},
            )
        )
    if (
        usable
        and not any(c.critical and c.status == "warn" for c in e.checks)
        and all(c.status == "pass" for c in checks)
        and e.method != "series.its"
    ):
        checks.append(Check("untreated_controls", "pass"))
    return e.with_checks(*s.issues(), *checks)


def result(
    s: Series,
    name: str,
    y: np.ndarray,
    pred: np.ndarray,
    se: float,
    inference: str,
    df: float = np.inf,
    tables: dict[str, pd.DataFrame] | None = None,
    confidence: float = 0.95,
    **meta: Any,
) -> Effect:
    if not 0 < confidence < 1:
        raise invalid_data("level")
    h = len(pred)
    observed = y[-h:]
    flat = flat_history(y, len(y) - h)
    if flat:
        # Fitting, averaging and bias correction can each cost a few ulps.
        tol = 8 * np.finfo(float).eps * abs(y[0])
        pred = np.where(abs(pred - observed) <= tol, observed, pred)
        if se <= tol:
            se = 0.0
    diff = observed - pred
    value = float(diff.mean())
    radius = float(t.ppf((1 + confidence) / 2, df)) * se
    p = float(2 * t.sf(abs(value) / se, df)) if se else float(value == 0)
    forecast = pd.DataFrame(
        {
            "time": s.data[s.time].to_numpy()[-h:],
            "observed": observed,
            "forecast": pred,
            "effect": diff,
            "cumulative": diff.cumsum(),
        }
    )
    interval = Interval(value, value - radius, value + radius)
    effect = Effect(
        "series." + name,
        s.outcome,
        "ATT",
        interval,
        level=confidence,
        total=Interval(*(v * h for v in interval)),
        observed=float(observed.mean()),
        counterfactual=float(pred.mean()),
        se=se,
        p_value=p,
        assumptions=lookup("series." + name).assumptions,
        inference=inference,
        n={"pre": len(y) - h, "post": h},
        tables={"forecast": forecast, **(tables or {})},
        meta={"min_p_value": 0.0, "p_min": 0.0, **meta},
    )
    if flat:
        return effect.with_checks(
            Check("series.flat", "warn", critical=True, params={"summary": True})
        )
    return effect
