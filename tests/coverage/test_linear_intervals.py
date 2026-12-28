import os

import numpy as np

from prodlift.stats.linear import ols, tsls


def test_linear_intervals() -> None:
    n = int(os.getenv("PRODLIFT_RUNS", "300"))
    rng = np.random.default_rng(411)
    errors = []
    for _ in range(n):
        z, u, v = rng.normal(size=(3, 250))
        d = 2 * z + u + v
        x = np.ones(len(z))
        fits = [ols(z + u, np.c_[x, z]), tsls(d + u, d, x, z)]
        errors.append([(f.coef[-1] - 1) / f.se[-1] for f in fits])
    coverage = np.mean(np.abs(errors) <= 1.96, axis=0)
    print(coverage, np.mean(errors, axis=0))
    lo, hi, bias = (0.91, 0.985, 0.2) if n < 2000 else (0.935, 0.965, 0.1)
    assert np.all((coverage >= lo) & (coverage <= hi))
    assert np.max(np.abs(np.mean(errors, axis=0))) <= bias
