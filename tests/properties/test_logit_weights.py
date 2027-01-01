import numpy as np

from prodlift.stats.logit import fit


def test_weighted_score_and_replication():
    rng = np.random.default_rng(17)
    x = rng.normal(size=(100, 3)) + 1
    y = rng.integers(2, size=len(x))
    w = rng.integers(4, size=len(x))
    for l2 in (0.0, 2.0):
        result = fit(y, x, weights=w, l2=l2)
        repeated = fit(y.repeat(w), x.repeat(w, axis=0), l2=l2)
        np.testing.assert_allclose(result.coef, repeated.coef, atol=1e-9)
        if not l2:
            np.testing.assert_allclose(x.T @ (w * (result.predict(x) - y)), 0, atol=1e-8)
