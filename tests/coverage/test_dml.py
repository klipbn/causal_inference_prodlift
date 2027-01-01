import os

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

import prodlift as pl


@pytest.mark.parametrize("name", ["dml_plr", "dml_irm"])
def test_dml_coverage(name: str) -> None:
    rng = np.random.default_rng(860)
    runs = int(os.getenv("PRODLIFT_RUNS", "300"))
    rows = []
    for seed in range(runs):
        x, z = rng.normal(size=(2, 800))
        d = (
            rng.binomial(1, expit(0.5 * x - z * 0.3))
            if name == "dml_irm"
            else x - z + rng.normal(size=len(x))
        )
        y = x + z + rng.normal(size=len(x))
        cs = pl.CrossSection(pd.DataFrame({"x": x, "z": z, "d": d, "y": y}), "y", "d", ("x", "z"))
        e = getattr(pl.obs, name)(cs, folds=3, repeats=1, seed=seed)
        rows.append(
            (e.absolute.low <= 0 <= e.absolute.high, e.absolute.value, e.se, e.p_value < 0.05)
        )
    cov, bias, se, size = np.mean(rows, axis=0)
    print(name, "coverage bias/se size", cov, bias / se, size)
    lo, hi, b, s = (0.935, 0.965, 0.1, 0.065) if runs >= 2000 else (0.91, 0.985, 0.2, 0.085)
    assert lo <= cov <= hi and abs(bias / se) <= b and size <= s
