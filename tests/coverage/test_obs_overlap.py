import os

import numpy as np
import pandas as pd

from prodlift.core.contracts import CrossSection
from prodlift.obs._overlap import diagnose, make_effect


def test_normal_effect():
    runs = int(os.getenv("PRODLIFT_RUNS", "300"))
    rng = np.random.default_rng(81)
    d = np.arange(400) % 2
    estimates = []
    covered = size = 0
    for _ in range(runs):
        y = rng.normal(size=len(d))
        cs = CrossSection(pd.DataFrame({"y": y, "d": d}), "y", "d")
        delta = y[d == 1].mean() - y[d == 0].mean()
        e = make_effect(
            cs, diagnose(cs), method="obs.regression", estimand="ATE", estimate=delta, se=0.1
        )
        covered += e.absolute.low <= 0 <= e.absolute.high
        size += e.p_value < 0.05
        estimates.append(e.absolute.value)
    bias = np.mean(estimates) / 0.1
    print(runs, covered / runs, size / runs, bias)
    quick = runs < 2000
    assert (0.91 if quick else 0.935) <= covered / runs <= (0.985 if quick else 0.965)
    assert size / runs <= (0.085 if quick else 0.065)
    assert abs(bias) <= (0.2 if quick else 0.1)
