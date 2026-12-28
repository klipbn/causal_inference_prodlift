"""One-step prediction for an observed noisy random walk."""

import os

import numpy as np

from prodlift.stats.kalman import fit


def test_walk_prediction():
    runs = int(os.getenv("PRODLIFT_RUNS", "300"))
    rng = np.random.default_rng(42)
    errors, scales = [], []
    for _ in range(runs):
        y = rng.normal(size=151).cumsum() + rng.normal(size=151)
        mean, se = fit(y[:-1]).forecast(1)
        errors.append(y[-1] - mean[0])
        scales.append(se[0])
    coverage = np.mean(np.abs(errors) <= 1.96 * np.array(scales))
    bias = abs(np.mean(errors)) / np.mean(scales)
    print(runs, coverage, bias)
    low, high, limit = (0.935, 0.965, 0.1) if runs >= 2000 else (0.915, 0.985, 0.2)
    assert low <= coverage <= high
    assert bias <= limit
