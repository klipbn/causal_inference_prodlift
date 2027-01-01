"""A treated mean just above the largest donor mean, with persistent shocks."""

import os

import numpy as np
import pandas as pd

import prodlift as lift


def test_split_ar() -> None:
    runs = int(os.environ.get("PRODLIFT_RUNS", "300"))
    rng = np.random.default_rng(427)
    i, t = np.indices((16, 120))
    df = pd.DataFrame({"i": i.ravel(), "t": t.ravel(), "g": np.where(i.ravel() == 0, 100, 0)})
    estimates = []
    for _ in range(runs):
        noise = rng.normal(size=i.shape)
        noise[:, 0] /= np.sqrt(1 - 0.7**2)
        for k in range(1, 120):
            noise[:, k] += 0.7 * noise[:, k - 1]
        df["y"] = (np.sin(t) - i * 0.1 + noise + 2 * ((i == 0) & (t >= 100))).ravel()
        r = lift.synth.sc(lift.Panel(df, "i", "t", "y", cohort="g"), inference="time_split")
        estimates.append(r.absolute)
    point, lo, hi = np.array(estimates).T
    coverage = np.mean((lo <= 2) & (2 <= hi))
    print(runs, coverage, np.mean(point) - 2, np.mean(hi - lo))
    assert np.isfinite(estimates).all() and coverage >= (0.935 if runs >= 2000 else 0.91)
    assert abs(np.mean(point) - 2) / np.std(point) < (0.2 if runs < 2000 else 0.1)
