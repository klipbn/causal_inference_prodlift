import numpy as np
import pandas as pd
import pytest

from prodlift import CrossSection, data, obs
from prodlift.stats import logit


class Unpenalized:
    def __init__(self, binary=False):
        self.binary = binary

    def fit(self, X, y):
        self.mean, self.sd = X.mean(0), X.std(0)
        z = self.design(X)
        self.coef = logit.fit(y, z).coef if self.binary else np.linalg.lstsq(z, y, rcond=None)[0]

    def design(self, X):
        return np.column_stack((np.ones(len(X)), (X - self.mean) / self.sd))

    def predict(self, X):
        z = self.design(X) @ self.coef
        return 1 / (1 + np.exp(-z)) if self.binary else z


def test_nhefs(golden):
    h = data.load("nhefs_complete")
    x = pd.get_dummies(
        h[
            [
                "sex",
                "race",
                "age",
                "education",
                "smokeintensity",
                "smokeyrs",
                "exercise",
                "active",
                "wt71",
            ]
        ],
        columns=["sex", "race", "education", "exercise", "active"],
        drop_first=True,
        dtype=float,
    ).astype(float)
    for name in ["age", "smokeintensity", "smokeyrs", "wt71"]:
        x[name + "_sq"] = x[name] ** 2
    cs = CrossSection(x.assign(y=h.wt82_71.astype(float), d=h.qsmk.astype(int)), "y", "d", tuple(x))
    e = obs.aipw(
        cs, outcome_model=Unpenalized(), propensity_model=Unpenalized(True), folds=1, trim=0
    )
    print(e.absolute.value, e.se)
    assert [e.absolute.value, e.se] == pytest.approx(
        golden("observational.nhefs.aipw_ate"), abs=1e-6
    )
