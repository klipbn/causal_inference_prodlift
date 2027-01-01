from copy import deepcopy
from typing import Any

import numpy as np
import pandas as pd

from prodlift.core.contracts import Series
from prodlift.core.effect import Effect
from prodlift.core.errors import invalid_data
from prodlift.core.registry import method

from ._common import estimate, flat_history, result, varying


@method(
    id="series.counterfactual",
    tier="validated",
    needs=Series,
    inference="placebo-t",
    estimands=("ATT",),
    designs=("single_event",),
    assumptions=("series.exchangeable",),
    references=("https://otexts.com/fpp3/tscv.html",),
    coverage=("test_series_coverage.py::test_series_null",),
)
def counterfactual(
    series: Series, *, model: Any, windows: int = 20, level: float = 0.95, seed: int = 0
) -> Effect:
    """Subtract mean rolling-origin forecast error from the observed gap.

    At each origin fit on controls varying in training, or time if none vary.
    For flat history carry forward the last value. Placebo errors then
    describe model bias at unchanged inputs and do not adjust the forecast.
    Student prediction limits assume independent normal horizon-average
    errors of stable mean and variance across non-overlapping test windows.

    Examples
    --------
    >>> from prodlift.stats.linear import Ridge
    >>> s=Series(pd.DataFrame(dict(t=range(20),y=np.arange(20.)**2)),"t","y",18)
    >>> counterfactual(s,model=Ridge()).claim.value
    'forecast'
    """

    def run(y: np.ndarray, x: np.ndarray, n: int) -> Effect:
        h = len(y) - n
        if not isinstance(windows, int) or windows < 2 or n < 2 * h + 2:
            raise invalid_data("windows, start")

        def forecast(i: int) -> np.ndarray:
            features = varying(x, i)
            if not features.shape[1]:
                features = np.arange(len(y), dtype=float)[:, None]
            future = features[i : i + h].copy()
            if flat_history(y, i):
                future[:] = features[i - 1]
            fitted = deepcopy(model)
            fitted.fit(features[:i].copy(), y[:i].copy())
            pred = np.asarray(fitted.predict(future), float).reshape(-1)
            if len(pred) != h or not np.isfinite(pred).all():
                raise invalid_data("model.predict")
            return pred

        k = min(windows, (n - 2) // h)
        origins = list(range(n - k * h, n, h))
        errors = np.array([(y[i : i + h] - forecast(i)).mean() for i in origins])
        bias = float(errors.mean())
        se = float(errors.std(ddof=1) * np.sqrt(1 + 1 / k))
        table = pd.DataFrame({"origin": origins, "error": errors})
        flat = flat_history(y, n)
        return result(
            series,
            "counterfactual",
            y,
            np.full(h, y[n - 1]) if flat else forecast(n) + bias,
            0.0 if flat else se,
            "constant" if flat else "placebo-t",
            k - 1,
            {"placebo": table},
            confidence=level,
            bias=bias,
        )

    return estimate(series, run)
