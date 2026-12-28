import os

import numpy as np

from prodlift.stats.delta import ratio, relative
from prodlift.stats.multiplicity import romano_wolf


def test_joint_null() -> None:
    runs = int(os.environ.get("PRODLIFT_RUNS", "300"))
    rng = np.random.default_rng(42)
    rejected = 0
    covered = np.zeros(2)
    for _ in range(runs):
        x = rng.normal(size=(200, 20))
        mu = x.mean(axis=0)
        p = romano_wolf(mu, (x - mu) / len(x), draws=499, rng=rng)
        rejected += int(p.min() <= 0.05)
        cov = np.cov(x[:, :2].T) / len(x)
        a, b = mu[:2] + [1, 3]
        value, se = ratio(a, b, cov)
        ci = relative(a, b, cov, level=0.95)
        assert ci is not None
        covered += [abs(value - 1 / 3) <= 1.96 * se, ci.low <= 1 / 3 <= ci.high]
    print(runs, rejected, covered)
    assert rejected / runs <= 0.065
    lower, upper = (0.935, 0.965) if runs >= 2000 else (0.91, 0.985)
    assert np.all((lower <= covered / runs) & (covered / runs <= upper))
