import os
from importlib.util import find_spec

import numpy as np
import pandas as pd
import pytest

from prodlift import CrossSection, uplift
from prodlift.bridge import causalml, stochtree
from prodlift.bridge.econml import forest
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


models = pytest.mark.parametrize(
    "fit",
    [
        uplift.learner,
        pytest.param(
            forest,
            marks=pytest.mark.skipif(find_spec("econml") is None, reason="requires forest extra"),
        ),
    ],
)


@models
def test_accuracy(fit):
    rng = np.random.default_rng(83)
    wins = 0
    losses = []
    runs = int(os.getenv("PRODLIFT_RUNS", "300")) if fit is uplift.learner else 100
    for _ in range(runs):
        x = rng.uniform(-1, 1, (2000, 6))
        a, b, c = x.T[:3]
        p = 0.5 + 0.22 * a * b + 0.18 * c**2 - 0.1
        d = rng.binomial(1, p)
        y = 4 * a * b + 3 * c**2 + d * (1 + a) + rng.normal(size=len(d))
        df = pd.DataFrame(x, columns=list("abcefg"))
        cs = CrossSection(df.assign(d=d, y=y), "y", "d", tuple(df))
        z = rng.uniform(-1, 1, x.shape)
        options = {
            "outcome_model": Quadratic(),
            "propensity": Assignment(),
            "folds": 2,
            "repeats": 1,
        }
        candidates = (
            uplift.learner(cs, kind="t", **options),
            uplift.learner(cs, kind="r", **options),
            fit(cs, **options),
        )
        t, r, candidate = [np.mean((model.predict(z) - 1 - z[:, 0]) ** 2) for model in candidates]
        losses.append((t, r, candidate))
        wins += max(r, candidate) < t
    print(runs, "wins", wins, "MSE T R", fit.__name__, np.mean(losses, axis=0))
    assert wins >= 0.95 * runs


@pytest.mark.parametrize(
    "fit",
    [
        uplift.learner,
        pytest.param(
            forest,
            marks=pytest.mark.skipif(find_spec("econml") is None, reason="requires forest extra"),
        ),
        *[
            pytest.param(
                fn, marks=pytest.mark.skipif(find_spec(pkg) is None, reason=f"requires {pkg}")
            )
            for pkg, fn in (("causalml", causalml.tree), ("stochtree", stochtree.bcf))
        ],
    ],
)
def test_interval(fit):
    runs = int(os.getenv("PRODLIFT_RUNS", "300"))
    rng = np.random.default_rng(987)
    results = []
    for i in range(runs):
        x = rng.normal(size=800)
        d = rng.integers(2, size=len(x))
        y = x + rng.normal(size=len(d))
        cs = CrossSection(pd.DataFrame({"y": y, "x": x, "d": d}), "y", "d", ("x",))
        e = fit(cs, folds=2, repeats=1, seed=i).effect
        results.append((e.absolute.value, e.se, e.absolute.low <= 0 <= e.absolute.high))
    bias, se, cov = np.mean(results, axis=0)
    print(runs, cov, 1 - cov, bias / se)
    if runs >= 2000:
        assert 0.935 <= cov <= 0.965 and abs(bias / se) <= 0.1
    else:
        assert 0.915 <= cov <= 0.985 and abs(bias / se) <= 0.2
