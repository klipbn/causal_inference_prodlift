import os

import numpy as np
import pandas as pd

from prodlift import CrossSection, uplift


def test_constant():
    runs = int(os.getenv("PRODLIFT_RUNS", "300"))
    rng = np.random.default_rng(42)
    values = []
    for seed in range(runs):
        x = rng.normal(size=600)
        d = rng.integers(2, size=len(x))
        y = rng.binomial(1, 0.4 + 0.1 * d + 0.1 * np.tanh(x))
        cs = CrossSection(pd.DataFrame({"y": y, "d": d}), "y", "d")
        values.append(
            [
                uplift.qini(cs, x).qini_auc,
                *uplift.rate(cs, x, seed=seed),
                *uplift.rate(cs, x, "qini", seed=seed),
            ]
        )
    auc, *results = np.array(values).T
    print("Qini AUC bias", auc.mean())
    bound = 0.2 if runs == 300 else 0.1
    assert abs(auc.mean()) < bound * auc.std()
    for v, low, high in np.array(results).reshape(2, 3, runs):
        coverage = np.mean((low <= 0) & (high >= 0))
        print("coverage, bias, width", coverage, v.mean(), np.mean(high - low))
        assert 0.93 <= coverage <= 0.97
        if runs == 2000:
            assert 0.935 <= coverage <= 0.965
        assert abs(v.mean()) < bound * v.std()
