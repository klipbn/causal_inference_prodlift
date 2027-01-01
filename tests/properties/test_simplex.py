import os

import numpy as np

from prodlift.stats.simplex import solve


def test_kkt() -> None:
    rng = np.random.default_rng(24)
    worst = 0.0
    for i in range(max(200, int(os.getenv("PRODLIFT_RUNS", "200")))):
        n, k = rng.integers(2, 45, size=2)
        a, b = rng.normal(size=(n, k)), rng.normal(size=n)
        if i % 5 == 0:
            a[:, -1] = a[:, 0]
        if i % 7 == 0:
            b = a.mean(axis=1)
        ridge = 0.25 if i % 2 else 0.0
        intercept = bool(i % 4 < 2)
        v = rng.uniform(0, 3, n) if i % 8 < 4 else None
        fit = solve(a, b, ridge=ridge, intercept=intercept, weights=v)
        w = fit.weights
        assert w.min() >= 0 and abs(w.sum() - 1) < 1e-12
        r = a @ w + fit.intercept - b
        weighted = r if v is None else v * r
        if intercept:
            assert abs(weighted.sum()) < 1e-7
        else:
            assert fit.intercept == 0
        g = 2 * (a.T @ weighted + ridge * w)
        worst = max(worst, float(np.max(g[w > 0]) - g.min()))
        assert worst < 1e-7, i
    print("max KKT error", worst)
