import numpy as np
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from prodlift.core.errors import DataProblem
from prodlift.stats.crossfit import folds, predict


def test_groups():
    groups = np.repeat(np.arange(30), 2)
    for strata in (groups % 3, np.arange(60) % 2):

        def split(strata=strata):
            return folds(60, 5, cluster=groups, strata=strata, rng=np.random.default_rng(7))

        f = split()
        np.testing.assert_array_equal(f, split())
        np.testing.assert_array_equal(f[::2], f[1::2])
        for s in np.unique(strata):
            assert np.ptp(np.bincount(f[strata == s], minlength=5)) == 0


def test_singletons():
    s = np.repeat(np.arange(50), 3)
    f = folds(len(s), 5, strata=s, rng=np.random.default_rng(0))
    assert np.ptp(np.bincount(f)) == 0
    assert all(len(set(f[s == i])) == 3 for i in range(50))


def test_subset_weights():
    f = np.repeat([2, 4, 7], 2)
    X = np.ones((6, 1))
    y = np.arange(6.0)
    w = y + 1
    use = y % 2 == 0
    model = LinearRegression()
    out = predict(model, X, y, f, weights=w, subset=use)
    for i, value in enumerate(out):
        train = use & (f != f[i])
        assert value == pytest.approx(np.average(y[train], weights=w[train]))
    assert not hasattr(model, "coef_")


def test_classifier():
    X = np.ones((8, 1))
    y = np.tile([0, 0, 0, 1], 2)
    np.testing.assert_allclose(
        predict(LogisticRegression(tol=1e-12), X, y, np.repeat([0, 1], 4)), 0.25
    )


def test_impossible():
    with pytest.raises(DataProblem):
        folds(4, 3, cluster=[1, 1, 2, 2], rng=np.random.default_rng())
    with pytest.raises(DataProblem):
        predict(
            LinearRegression(),
            np.ones((4, 1)),
            np.arange(4),
            [0, 0, 1, 1],
            subset=[True, True, False, False],
        )


@pytest.mark.parametrize("process", [False, True])
def test_locked_model(process):
    import multiprocessing
    import threading

    class LockedMean:
        def __init__(self):
            self.lock = multiprocessing.Lock() if process else threading.Lock()

        def fit(self, X, y, sample_weight=None):
            with self.lock:
                self.mean = np.average(y, weights=sample_weight)

        def predict(self, X):
            with self.lock:
                return np.full(len(X), self.mean)

    out = predict(LockedMean(), np.ones((4, 1)), [1, 3, 5, 9], [0, 0, 1, 1])
    np.testing.assert_array_equal(out, [7, 7, 2, 2])


def test_named_columns():
    import pandas as pd
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import make_pipeline

    X = pd.DataFrame({"x": [1, 2, 3, 4]}, index=[7, 3, 8, 2])
    model = make_pipeline(ColumnTransformer([("x", "passthrough", ["x"])]), LinearRegression())
    out = predict(model, X, [3, 5, 7, 9], [0, 0, 1, 1])
    np.testing.assert_allclose(out, [3, 5, 7, 9])
