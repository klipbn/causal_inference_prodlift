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


def estimate(s: Series, run: Callable[..., Effect]) -> Effect:
    n = int((s.data[s.time] < s.start).sum())
    if n >= len(s.data) or s.outcome in s.controls:
        raise invalid_data("start, controls")

    def one(name: str) -> Effect:
        # A shifted sibling must not contaminate the control's forecast.
        cols = list(s.controls) if name == s.outcome else []
        return run(s.data[name].to_numpy(float), s.data[cols].to_numpy(float), n)

    e = one(s.outcome)
    checks = []
    for c in s.controls:
        test = one(c)
        warn = test.absolute.low > 0 or test.absolute.high < 0
        checks.append(
            Check(
                "series.shift" if warn else "series.stable",
                "warn" if warn else "pass",
                statistic=test.absolute.value,
                params={"control": c},
            )
        )
    if checks and all(c.status == "pass" for c in checks) and e.method != "series.its":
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
    **meta: Any,
) -> Effect:
    h = len(pred)
    observed = y[-h:]
    diff = observed - pred
    value = float(diff.mean())
    radius = float(t.ppf(0.975, df)) * se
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
    return Effect(
        "series." + name,
        s.outcome,
        "ATT",
        interval,
        total=Interval(*(v * h for v in interval)),
        observed=float(observed.mean()),
        counterfactual=float(pred.mean()),
        se=se,
        p_value=p,
        assumptions=lookup("series." + name).assumptions,
        inference=inference,
        n={"pre": len(y) - h, "post": h},
        tables={"forecast": forecast, **(tables or {})},
        meta={"p_min": 0.0, **meta},
    )
