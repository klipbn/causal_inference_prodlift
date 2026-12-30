import os

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

import prodlift as lift


@pytest.mark.parametrize("name", ["entropy_balance", "cbps"])
@pytest.mark.parametrize("target", ["ATT", "ATE", "ATO"])
def test_balance_inference(name, target):
    runs = int(os.getenv("PRODLIFT_RUNS", "300"))
    rng = np.random.default_rng(83)
    values = []
    method = getattr(lift.obs, name)
    for _ in range(runs):
        x = rng.normal(size=800)
        d = rng.binomial(1, expit(0.5 * x))
        y = 2 * x + 0.3 * x**2 + rng.normal(size=len(x))
        cs = lift.CrossSection(pd.DataFrame({"x": x, "d": d, "y": y}), "y", "d", ("x",))
        e = method(cs, estimand=target)
        values.append(
            (e.absolute.value, e.se, e.absolute.low <= 0 <= e.absolute.high, e.p_value < 0.05)
        )
    bias, se, coverage, size = np.mean(values, axis=0)
    print(name, target, runs, coverage, size, bias / se)
    low, high, limit, tol = (
        (0.935, 0.965, 0.065, 0.1) if runs >= 2000 else (0.91, 0.985, 0.085, 0.2)
    )
    assert low <= coverage <= high and size <= limit and abs(bias) <= tol * se
