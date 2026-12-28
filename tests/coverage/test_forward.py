"""Exchangeable null with 50 donors and a common seasonal component."""

import os

import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp

import prodlift as lift


def test_forward_null() -> None:
    runs = int(os.environ.get("PRODLIFT_RUNS", "300"))
    rng = np.random.default_rng(41)
    i, t = np.indices((51, 24))
    df = pd.DataFrame({"i": i.ravel(), "t": t.ravel(), "g": np.where(i.ravel() == 0, 12, 0)})
    p = []
    gaps = []
    for _ in range(runs):
        df["y"] = (np.sin(t) + rng.normal(size=t.shape)).ravel()
        result = lift.synth.forward(lift.Panel(df, "i", "t", "y", cohort="g"))
        assert result.p_value is not None
        p.append(result.p_value)
        gaps.append(result.tables["path"].gap.to_numpy()[12:])
    size = np.mean(np.array(p) < 0.05)
    naive = np.mean(ttest_1samp(gaps, 0, axis=1).pvalue < 0.05)
    bias = abs(np.mean(gaps)) / np.std(np.mean(gaps, axis=1), ddof=1)
    print("runs, placebo size, naive size, standardized bias", runs, size, naive, bias)
    assert size <= (0.07 if runs < 2000 else 0.065)
    assert bias <= (0.2 if runs < 2000 else 0.1)
