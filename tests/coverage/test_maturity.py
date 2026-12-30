import os

import numpy as np
import pandas as pd

from prodlift.longterm import maturity


def test_immature_cohorts() -> None:
    runs = int(os.getenv("PRODLIFT_RUNS", "300"))
    rng = np.random.default_rng(0)
    truth = 0.1 * (1 - np.exp(-30 / 8))
    results = []
    n = 40000
    for _ in range(runs):
        c = rng.integers(0, 45, n)
        t = c + np.floor(rng.exponential(8, n))
        t[rng.random(n) >= 0.1] = np.nan
        r = maturity(
            pd.DataFrame({"c": c, "t": t}), exposed_at="c", converted_at="t", as_of=45, horizon=30
        )
        y = r.matured
        results.append((((t < 45) & (t - c < 30)).mean(), y.value, r.se, y.low <= truth <= y.high))
    raw, est, se, coverage = np.mean(results, axis=0)
    print(runs, truth, raw, est, se, coverage)
    assert abs(raw - 0.083) < 0.0005
    assert abs(est - truth) < min(0.0005, se * (0.2 if runs < 2000 else 0.1))
    assert 0.915 <= coverage <= 0.985 if runs < 2000 else 0.935 <= coverage <= 0.965
