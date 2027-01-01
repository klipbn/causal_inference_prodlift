import os

import numpy as np

from prodlift.stats.demean import absorb


def test_known_variance_twfe() -> None:
    runs = int(os.getenv("PRODLIFT_RUNS", "300"))
    rng = np.random.default_rng(255)
    i, t = np.nonzero(rng.random((40, 8)) < 0.7)
    w = rng.uniform(0.2, 2, len(i))
    x = rng.normal(size=len(i)) + i + t
    y = 2 * x + i - t + rng.normal(size=(runs, len(i))) / np.sqrt(w)
    residual = absorb(np.column_stack((x, y.T)), (i, t), w)
    z = residual[:, 0]
    errors = (z * w @ residual[:, 1:] / (z * w @ z) - 2) * np.sqrt(z * w @ z)
    coverage = np.mean(abs(errors) <= 1.95996398454)
    print(runs, coverage, errors.mean())
    low, high, bias = (0.935, 0.965, 0.1) if runs >= 2000 else (0.91, 0.985, 0.2)
    assert low <= coverage <= high
    assert abs(errors.mean()) <= bias
