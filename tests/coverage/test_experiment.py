import os

import numpy as np
import pandas as pd
import pytest

import prodlift as lift
from prodlift import experiment


@pytest.mark.parametrize("method", ["mean", "ratio", "quantile"])
def test_unit_inference(method):
    runs = int(os.environ.get("PRODLIFT_RUNS", "300"))
    rng = np.random.default_rng(622)
    metrics = (
        lift.Mean("mean", "y"),
        lift.Ratio("ratio", "y", "d"),
        lift.Quantile("quantile", "y", 0.5),
    )
    values = []
    naive = 0
    for i in range(runs):
        repeat = 5 if method == "ratio" else 1
        unit = np.repeat(np.arange(400), repeat)
        d = rng.integers(1, 6, len(unit))
        y = 5 + rng.normal(size=400)[unit] + rng.normal(size=len(unit)) * 0.25
        if method == "ratio":
            y *= d
            rows = lift.Trial(pd.DataFrame({"v": unit // 200, "y": y, "d": d}), "v", 0, metrics)
            naive += experiment.ratio(rows, metric="ratio").p_value < 0.05
        trial = lift.Trial(
            pd.DataFrame({"v": unit // 200, "u": unit, "y": y, "d": d}), "v", 0, metrics, unit="u"
        )
        kwargs = {"seed": i, "draws": 399} if method == "quantile" else {}
        e = getattr(experiment, method)(trial, metric=method, **kwargs)
        values.append(
            (e.absolute.value, e.se, e.absolute.low <= 0 <= e.absolute.high, e.p_value < 0.05)
        )
    bias, se, coverage, size = np.mean(values, axis=0)
    print(method, runs, coverage, size, bias / se, naive / runs)
    low, high, limit, tol = (
        (0.935, 0.965, 0.065, 0.1) if runs >= 2000 else (0.91, 0.985, 0.085, 0.2)
    )
    assert low <= coverage <= high and size <= limit and abs(bias) <= tol * se
    if method == "ratio":
        assert naive / runs > 0.2
