"""Spatial rank test under the null with exchangeable units."""

import os

import numpy as np
import pandas as pd

import prodlift as lift


def test_sdid_null() -> None:
    runs = int(os.environ.get("PRODLIFT_RUNS", "300"))
    rng = np.random.default_rng(41)
    i, t = np.indices((25, 30))
    df = pd.DataFrame({"i": i.ravel(), "t": t.ravel(), "g": np.where(i.ravel() == 0, 20, 0)})
    estimates = []
    rejected = covered = 0
    for _ in range(runs):
        df["y"] = (np.sin(t) + rng.normal(size=t.shape)).ravel()
        r = lift.synth.sdid(lift.Panel(df, "i", "t", "y", cohort="g"))
        assert r.p_value is not None
        rejected += r.p_value < 0.05
        covered += r.absolute.low <= 0 <= r.absolute.high
        estimates.append(r.absolute.value)
    bias = abs(np.mean(estimates)) / np.std(estimates, ddof=1)
    assert covered / runs >= (0.91 if runs < 2000 else 0.935)
    print(covered / runs, "runs, size, standardized bias", runs, rejected / runs, bias)
    assert rejected / runs <= (0.085 if runs < 2000 else 0.065)
    assert bias <= (0.2 if runs < 2000 else 0.1)
