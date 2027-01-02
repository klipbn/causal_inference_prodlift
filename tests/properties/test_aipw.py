import numpy as np
import pandas as pd
import pytest

import prodlift as lift
from tests.compare import same


def sample():
    rng = np.random.default_rng(34)
    x = rng.normal(size=1200)
    d = rng.binomial(1, 1 / (1 + np.exp(-x / 2)))
    y = rng.binomial(1, 1 / (1 + np.exp(-x / 3 - d)))
    return lift.CrossSection(pd.DataFrame({"x": x, "d": d, "y": y}), "y", "d", ("x",))


@pytest.mark.parametrize("target", ["ATE", "ATT", "ATO"])
def test_bounded(target):
    cs = sample()
    a = lift.obs.aipw(cs, estimand=target, folds=3, repeats=3)
    t = lift.obs.tmle(cs, estimand=target, folds=3, repeats=3)
    assert -1 <= t.absolute.value <= 1
    assert abs(t.absolute.value - a.absolute.value) < 0.2 * a.se
    for e in (a, t):
        assert e.absolute.value == np.median(e.tables["splits"].estimate)
        assert e.claim == lift.Claim.ASSOCIATION
        assert same(lift.rerun(e, cs), e)
        assert e.to_json()


def test_bounds():
    with pytest.raises(lift.DataProblem):
        lift.obs.tmle(sample(), bounds=(0, 0.5))


def test_targeting_recovers_contrast_with_constant_start():
    class Constant:
        def fit(self, X, y):
            self.value = 0.5

        def predict(self, X):
            return np.full(len(X), self.value)

    df = pd.DataFrame({"y": [0, 0, 0, 1, 0, 1, 1, 1] * 20, "d": [0, 0, 0, 0, 1, 1, 1, 1] * 20})
    cs = lift.CrossSection(df, "y", "d")
    result = lift.obs.tmle(
        cs, folds=np.arange(len(df)) % 2, outcome_model=Constant(), propensity_model=Constant()
    )
    assert result.absolute.value == pytest.approx(0.5)
