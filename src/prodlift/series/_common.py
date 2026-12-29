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


def estimate(
    s: Series,
    run: Callable[..., Effect],
    *,
    diagnostic: Callable[[np.ndarray, int], tuple[float, bool]] | None = None,
) -> Effect:
    n = int((s.data[s.time] < s.start).sum())
    if n >= len(s.data) or s.outcome in s.controls:
        raise invalid_data("start, controls")

    usable = [c for c in s.controls if s.data[c].iloc[:n].nunique() > 1]

    def one(name: str) -> Effect:
        # A shifted sibling must not contaminate the control's forecast.
        cols = list(s.controls) if name == s.outcome else []
        return run(s.data[name].to_numpy(float), s.data[cols].to_numpy(float), n)

    e = one(s.outcome)
    mode, _, lag = e.inference.partition(":")
    checks = [Check("series." + mode, "pass", statistic=0.0, params={"summary": True, "lag": lag})]
    for c in s.controls:
        if diagnostic:
            statistic, warn = diagnostic(s.data[c].to_numpy(float), n)
        else:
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
    return Effect(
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
