import numpy as np
import pandas as pd
import pytest

import prodlift as lift
from prodlift import uplift


class Audit:
    calls = 0

    def fit(self, X, y):
        Audit.calls += 1
        self.ids = set(X[:, 0])
        self.avg = y.mean()

    def predict(self, X):
        assert self.ids.isdisjoint(X[:, 0])
        return np.full(len(X), self.avg)


def test_oof():
    df = pd.DataFrame({"x": np.arange(120), "d": [0, 1] * 60, "y": np.arange(120.0) ** 2})
    cs = lift.CrossSection(df, "y", "d", ("x",))
    before = cs.data.copy()
    model = Audit()
    Audit.calls = 0
    m = uplift.learner(cs, outcome_model=model, propensity=model, folds=3, repeats=1)
    assert Audit.calls == 9 and not hasattr(model, "ids")
    assert isinstance(m, lift.UpliftModel)
    assert m.overlaps(lift.CrossSection(df.iloc[4:8].reset_index(drop=True), "y", "d", ("x",)))
    assert not m.overlaps(lift.CrossSection(df.assign(x=df.x + 500), "y", "d", ("x",)))
    assert m.spec.id == "uplift.learner"
    np.testing.assert_array_equal(m.predict(df), m.predict(df[["x"]].to_numpy()))
    pd.testing.assert_frame_equal(cs.data, before)
    with pytest.raises(ValueError):
        m.scores[0] = 0
    with pytest.raises(lift.DataProblem):
        uplift.learner(cs, folds=1)


@pytest.mark.parametrize("leak", ["y", "d"])
def test_leakage(leak):
    df = pd.DataFrame({"x": np.arange(40), "y": np.arange(40), "d": [0, 1] * 20})
    with pytest.raises(lift.DataProblem):
        uplift.learner(lift.CrossSection(df, "y", "d", ("x", leak)))


def test_shared_fit(monkeypatch):
    from prodlift.stats.logit import Logit

    calls = 0
    original = Logit.fit

    def count(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(Logit, "fit", count)
    df = pd.DataFrame({"x": np.arange(120), "y": np.arange(120.0) ** 2, "d": [0, 1] * 60})
    cs = lift.CrossSection(df, "y", "d", ("x",))
    first = uplift.learner(cs, kind="t", folds=2, repeats=1)
    second = uplift.learner(cs, kind="r", folds=2, repeats=1)
    np.testing.assert_array_equal(first.scores, second.scores)
    assert calls == 2
    cs.data.loc[0, "y"] += 200
    third = uplift.learner(cs, folds=2, repeats=1)
    assert calls == 4 and third.scores[0] != first.scores[0]
