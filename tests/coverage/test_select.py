import os

import numpy as np
import pandas as pd

from prodlift import CrossSection, uplift
from tests.coverage.test_uplift import Assignment, Quadratic


def draw(rng, n, heterogeneous):
    x = rng.uniform(-1, 1, (n, 6))
    a, b, c = x.T[:3]
    d = rng.binomial(1, 0.5 + 0.22 * a * b + 0.18 * c**2 - 0.1)
    y = 4 * a * b + 3 * c**2 + d * (1 + heterogeneous * a) + rng.normal(size=n)
    df = pd.DataFrame(x, columns=list("abcefg"))
    return CrossSection(df.assign(d=d, y=y), "y", "d", tuple(df))


def test_selection():
    rng = np.random.default_rng(83)
    options = {"outcome_model": Quadratic(), "propensity": Assignment(), "folds": 2, "repeats": 1}
    runs = int(os.getenv("PRODLIFT_RUNS", "300"))
    for heterogeneous, n in [(True, 100), (False, runs)]:
        wins = 0
        for _ in range(n):
            train = draw(rng, 2000, heterogeneous)
            models = [uplift.learner(train, kind=k, **options) for k in ("t", "r", "dr")]
            test = rng.uniform(-1, 1, (2000, 6))
            valid = draw(rng, 2000, heterogeneous)
            best = uplift.select(valid, models, **options)
            if heterogeneous:
                errors = [np.mean((m.predict(test) - 1 - test[:, 0]) ** 2) for m in [*models, best]]
                wins += errors[-1] <= np.median(errors[:-1])
            else:
                wins += best.effect.meta["selection"]["winner"] == "constant"
        print("heterogeneous", heterogeneous, wins, n, flush=True)
        assert wins >= n * (0.95 if heterogeneous else 0.8)
