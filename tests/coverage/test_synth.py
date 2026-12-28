"""Seasonal null across the full factorial design, balanced within each run block."""

import os
from itertools import product

import numpy as np
import pandas as pd
import pytest
from scipy.signal import lfilter

import prodlift as lift


@pytest.mark.parametrize("treated", [1, 5])
def test_seasonal_placebo(treated: int) -> None:
    runs = int(os.getenv("PRODLIFT_RUNS", "300"))
    rng = np.random.default_rng(481)
    grid = list(product((15, 60), (20, 100), (0.0, 0.7)))
    estimates = []
    hits = rejects = 0
    for seed in range(runs):
        donors, periods, rho = grid[seed % len(grid)]
        i, t = np.indices((treated + donors, periods))
        noise = rng.normal(size=i.shape)
        noise[:, 0] /= np.sqrt(1 - rho**2)
        y = 100 + 5 * np.sin(2 * np.pi * t / 12) + lfilter([1], [1, -rho], noise)
        df = pd.DataFrame(
            {
                "i": i.ravel(),
                "t": t.ravel(),
                "y": y.ravel(),
                "g": np.where(i.ravel() < treated, periods * 3 // 4, 0),
            }
        )
        panel = lift.Panel(df, "i", "t", "y", cohort="g")
        e = lift.synth.sdid(panel, draws=39, seed=seed)
        assert e.meta["min_p_value"] == 1 / (donors + 1 if treated == 1 else 40)
        assert e.p_value is not None
        rejects += e.p_value < 0.05
        hits += e.absolute.low <= 0 <= e.absolute.high
        estimates.append(e.absolute.value)
    bias = abs(np.mean(estimates)) / np.std(estimates, ddof=1)
    print(treated, runs, hits / runs, rejects / runs, bias)
    assert hits / runs >= (0.935 if runs >= 2000 else 0.91)
    assert rejects / runs <= (0.065 if runs >= 2000 else 0.085)
    assert bias <= (0.1 if runs >= 2000 else 0.2)
