import os

import numpy as np
import pandas as pd

from prodlift import CrossSection, uplift
from prodlift.stats.linear import Ridge
from prodlift.stats.logit import Logit


class Quadratic:
    """Flexible nuisance regression with pairwise interactions."""

    def features(self, x):
        i, j = np.triu_indices(x.shape[1])
        return np.column_stack((x, x[:, i] * x[:, j]))

    def fit(self, x, y):
        self.model = Ridge()
        self.model.fit(self.features(x), y)

    def predict(self, x):
        return self.model.predict(self.features(x))


class Assignment(Quadratic):
    def fit(self, x, y):
        self.model = Logit((1.0,)).fit(self.features(x), y)


def test_accuracy():
    rng = np.random.default_rng(83)
    wins = 0
    losses = []
    for _ in range(100):
        x = rng.uniform(-1, 1, (2000, 6))
        a, b, c = x.T[:3]
        p = 0.5 + 0.22 * a * b + 0.18 * c**2 - 0.1
        d = rng.binomial(1, p)
        y = 4 * a * b + 3 * c**2 + d * (1 + a) + rng.normal(size=len(d))
        df = pd.DataFrame(x, columns=list("abcefg"))
        cs = CrossSection(df.assign(d=d, y=y), "y", "d", tuple(df))
        z = rng.uniform(-1, 1, x.shape)
        t, r, dr = [
            np.mean(
                (
                    uplift.learner(
                        cs,
                        kind=k,
                        outcome_model=Quadratic(),
                        propensity=Assignment(),
                        folds=2,
                        repeats=1,
                    ).predict(z)
                    - 1
                    - z[:, 0]
                )
                ** 2
            )
            for k in ("t", "r", "dr")
        ]
        losses.append((t, r, dr))
        wins += max(r, dr) < t
    print("wins", wins, "MSE T R DR", np.mean(losses, axis=0))
    assert wins >= 95


def test_interval():
    runs = int(os.getenv("PRODLIFT_RUNS", "300"))
    rng = np.random.default_rng(987)
    results = []
    for i in range(runs):
        x = rng.normal(size=800)
        d = rng.integers(2, size=len(x))
        y = x + rng.normal(size=len(d))
        cs = CrossSection(pd.DataFrame({"y": y, "x": x, "d": d}), "y", "d", ("x",))
        e = uplift.learner(cs, folds=2, repeats=1, seed=i).effect
        results.append((e.absolute.value, e.se, e.absolute.low <= 0 <= e.absolute.high))
    bias, se, cov = np.mean(results, axis=0)
    print(runs, cov, 1 - cov, bias / se)
    if runs >= 2000:
        assert 0.935 <= cov <= 0.965 and abs(bias / se) <= 0.1
    else:
        assert 0.915 <= cov <= 0.985 and abs(bias / se) <= 0.2
