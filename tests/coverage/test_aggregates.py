"""Student intervals for Gaussian unit means reconstructed from merged moments."""

import os

import numpy as np
import pandas as pd
from scipy.stats import t

from prodlift import Aggregates


def test_merged_mean():
    runs = int(os.getenv("PRODLIFT_RUNS", "300"))
    rng = np.random.default_rng(42)
    errors = []
    for _ in range(runs):
        df = pd.DataFrame({"v": 0, "x": 1e9 + rng.normal(size=101)})
        a = Aggregates.from_frame(df.iloc[:37], "v", "x")
        b = Aggregates.from_frame(df.iloc[37:], "v", "x")
        merged = Aggregates.from_table(a.table, "v", "x") + Aggregates.from_table(b.table, "v", "x")
        m = merged.stats(0)
        np.testing.assert_allclose(m.cov, (a + b).stats(0).cov, rtol=0, atol=1e-9)
        errors.append((m.means[0] - 1e9) / np.sqrt(m.cov[0, 0] / (m.n - 1)))
    coverage = np.mean(np.abs(errors) <= t.ppf(0.975, 100))
    bias = np.mean(errors)
    print(runs, coverage, 1 - coverage, bias)
    lo, hi, limit = (0.935, 0.965, 0.1) if runs >= 2000 else (0.91, 0.985, 0.2)
    assert lo <= coverage <= hi and abs(bias) <= limit
