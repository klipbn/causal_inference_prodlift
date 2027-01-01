import os

import numpy as np
from scipy.special import expit

from prodlift.stats.logit import fit


def test_logit_wald():
    runs = int(os.environ.get("PRODLIFT_RUNS", "300"))
    rng = np.random.default_rng(23)
    z = []
    for _ in range(runs):
        x = np.column_stack((np.ones(600), rng.normal(size=(600, 2))))
        y = rng.binomial(1, expit(x @ [0.3, 0.7, 0]))
        model = fit(y, x)
        p = model.predict(x)
        se = np.sqrt(np.linalg.inv(x.T @ ((p * (1 - p))[:, None] * x))[2, 2])
        z.append(model.coef[2] / se)
    coverage = np.mean(np.abs(z) <= 1.95996398454)
    print(runs, coverage, np.mean(z))
    low, high, bias = (0.935, 0.965, 0.1) if runs >= 2000 else (0.915, 0.985, 0.2)
    assert low <= coverage <= high
    assert abs(np.mean(z)) <= bias
