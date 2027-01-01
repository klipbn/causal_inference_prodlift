import os

import numpy as np
import pandas as pd
import pytest

import prodlift as pl


@pytest.mark.parametrize("scenario", ["tbr", "tbr_ar", "pairs", "outliers"])
def test_geo_methods(scenario: str) -> None:
    runs = int(os.getenv("PRODLIFT_RUNS", "300"))
    rng = np.random.default_rng(73)
    rows = []
    for _ in range(runs):
        if scenario.startswith("tbr"):
            x = rng.normal(10, 2, 50)
            noise = rng.normal(size=50)
            if scenario == "tbr_ar":
                for t in range(1, 50):
                    noise[t] = 0.5 * noise[t - 1] + np.sqrt(0.75) * noise[t]
            y = 3 + 2 * x + noise
            f = pd.DataFrame(
                {
                    "i": np.repeat([0, 1], 50),
                    "t": list(range(50)) * 2,
                    "y": np.r_[x, y],
                    "d": [0] * 90 + [1] * 10,
                }
            )
            e = pl.geo.tbr(pl.Panel(f, "i", "t", "y", treated="d"))
        else:
            x = rng.uniform(5, 15, 40)
            y = rng.normal(size=40)
            if scenario == "outliers":
                y[:2] *= 100
            f = pd.DataFrame(
                {
                    "pair": list(range(40)) * 2,
                    "d": [0] * 40 + [1] * 40,
                    "y": np.r_[np.zeros(40), y],
                    "x": np.r_[np.zeros(40), x],
                }
            )
            trial = pl.Trial(f, "d", 0, (pl.Mean("y", "y"), pl.Mean("x", "x")), strata="pair")
            e = pl.geo.trimmed_match(trial, "y", "x")
        rows.append(
            (e.absolute.low <= 0 <= e.absolute.high, e.absolute.value, e.se, e.p_value < 0.05)
        )
    cov, bias, se, size = np.mean(rows, axis=0)
    print(scenario, "coverage bias/se size", cov, bias / se, size)
    lo, hi, b, s = (0.935, 0.965, 0.1, 0.065) if runs >= 2000 else (0.91, 0.985, 0.2, 0.085)
    assert lo <= cov <= hi and abs(bias / se) <= b and size <= s
