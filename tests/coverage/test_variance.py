import os

import numpy as np
import pandas as pd
import pytest

import prodlift as lift
from prodlift import experiment


@pytest.mark.parametrize(
    "method", ["cuped", "cupac", "stratified", "cuped_ratio", "stratified_ratio"]
)
def test_variance(method):
    runs = int(os.environ.get("PRODLIFT_RUNS", "300"))
    rng = np.random.default_rng(630)
    values = []
    baseline = []
    for i in range(runs):
        x, z, noise = rng.normal(size=(3, 600))
        s = (z > 0).astype(int)
        d = rng.integers(1, 5, len(x))
        y = 10 + x * x + x + s + noise
        df = pd.DataFrame({"v": np.arange(len(x)) % 2, "x": x, "s": s, "y": y, "d": d})
        metric = (
            lift.Ratio("m", "y", "d", ("x",))
            if method.endswith("ratio")
            else lift.Mean("m", "y", ("x",))
        )
        t = lift.Trial(df, "v", 0, (metric,), strata="s")
        kwargs = {}
        if method == "cupac":
            baseline.append(experiment.cuped(t, metric="m").se)
            kwargs = {"features": ["x"], "seed": i}
        e = getattr(experiment, method.split("_")[0])(t, metric="m", **kwargs)
        values.append(
            (e.absolute.value, e.se, e.absolute.low <= 0 <= e.absolute.high, e.p_value < 0.05)
        )
    bias, se, coverage, size = np.mean(values, axis=0)
    print(method, runs, coverage, size, bias / se, se, np.mean(baseline) if baseline else "")
    low, high, limit, tol = (
        (0.935, 0.965, 0.065, 0.1) if runs >= 2000 else (0.91, 0.985, 0.085, 0.2)
    )
    assert low <= coverage <= high and size <= limit and abs(bias) <= tol * se
    if baseline:
        assert se < np.mean(baseline)
