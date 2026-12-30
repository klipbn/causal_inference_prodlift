import os

import numpy as np
import pandas as pd
import pytest

from prodlift import CrossSection, obs


class CellMean:
    def __init__(self, omit):
        self.omit = omit

    def fit(self, X, y):
        self.values = [y.mean() if self.omit else y[X[:, 0] == i].mean() for i in range(2)]

    def predict(self, X):
        return np.take(self.values, X[:, 0].astype(int))


@pytest.mark.parametrize("method", ["aipw", "tmle"])
@pytest.mark.parametrize("bad_y,bad_p", [(False, True), (True, False), (True, True)])
def test_robustness(method, bad_y, bad_p):
    runs = int(os.getenv("PRODLIFT_RUNS", "300"))
    rng = np.random.default_rng(2026)
    errors = []
    for i in range(runs):
        x = rng.integers(2, size=4000)
        d = rng.binomial(1, 0.42 + 0.16 * x)
        y = rng.binomial(1, 0.42 + 0.16 * x)
        cs = CrossSection(pd.DataFrame({"x": x, "d": d, "y": y}), "y", "d", ("x",))
        e = getattr(obs, method)(
            cs,
            outcome_model=CellMean(bad_y),
            propensity_model=CellMean(bad_p),
            folds=2,
            repeats=1,
            seed=i,
        )
        errors.append((e.absolute.value, e.se, e.absolute.low <= 0 <= e.absolute.high))
    bias, se, cov = np.mean(errors, axis=0)
    print(method, bad_y, bad_p, cov, 1 - cov, bias / se)
    if bad_y and bad_p:
        assert cov < 0.91
    elif runs >= 2000:
        assert 0.935 <= cov <= 0.965 and abs(bias / se) <= 0.1
    else:
        assert 0.915 <= cov <= 0.985 and abs(bias / se) <= 0.2
