import os

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from prodlift import CrossSection, obs


@pytest.mark.parametrize("name", ["ipw", "regression"])
@pytest.mark.parametrize("target", ["ATE", "ATT", "ATO"])
def test_obs_null(name, target):
    runs = int(os.getenv("PRODLIFT_RUNS", "300"))
    rng = np.random.default_rng(42)
    estimates = []
    for _ in range(runs):
        x, noise = rng.normal(size=(2, 1000))
        a = rng.binomial(1, expit(0.5 * x - 0.3))
        cs = CrossSection(pd.DataFrame({"x": x, "y": 2 * x + noise, "a": a}), "y", "a", ("x",))
        e = getattr(obs, name)(cs, target)
        estimates.append(
            (e.absolute.value, e.se, e.absolute.low <= 0 <= e.absolute.high, e.p_value < 0.05)
        )
    mean, se, coverage, size = np.mean(estimates, axis=0)
    bias = abs(mean) / se
    print(name, target, runs, coverage, size, bias)
    low, high, limit, cap = (
        (0.935, 0.965, 0.1, 0.065) if runs >= 2000 else (0.91, 0.985, 0.2, 0.085)
    )
    assert low <= coverage <= high and size <= cap and bias <= limit
