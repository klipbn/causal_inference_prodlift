import os

import numpy as np

from prodlift.stats.sequential import confidence_sequence


def test_peeking():
    runs = int(os.environ.get("PRODLIFT_RUNS", "300"))
    rng = np.random.default_rng(1)
    looks = np.arange(100, 10001, 100)
    hits = 0
    for _ in range(runs):
        x = rng.exponential(size=10000) - 1
        means = x.cumsum()[looks - 1] / looks
        sd = np.sqrt((x * x).cumsum()[looks - 1] / looks - means**2)
        bounds = [
            confidence_sequence(m, s, int(n), alpha=0.05, planned_n=5000)
            for m, s, n in zip(means, sd, looks, strict=True)
        ]
        hits += any(lo > 0 or hi < 0 for lo, hi in bounds)
    print(hits, runs)
    assert hits / runs <= 0.05
