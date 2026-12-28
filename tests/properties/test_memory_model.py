import numpy as np

from prodlift.stats.crossfit import folds, predict


class Memory:
    def fit(self, X, y):
        self.answers = dict(zip(X[:, 0], y, strict=True))

    def predict(self, X):
        return [self.answers.get(i, fallback) for i, fallback in X]


def test_noise():
    rng = np.random.default_rng(42)
    n = 10000
    y = rng.normal(size=n)
    X = np.column_stack((np.arange(n), rng.normal(size=n)))
    out = predict(Memory(), X, y, folds(n, 5, rng=rng))
    np.testing.assert_array_equal(out, X[:, 1])
    assert abs(np.corrcoef(out, y)[0, 1]) < 0.04
