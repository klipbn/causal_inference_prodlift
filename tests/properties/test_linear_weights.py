import numpy as np

from prodlift.stats.linear import Ridge, ols, tsls


def test_weight_scaling() -> None:
    x, y, z, w = np.random.default_rng(9).normal(size=(4, 100))
    w = np.exp(w)
    d = z + y
    for kappa in (0.0, 1.0):
        fit = tsls(y, d, x, z, weights=w, kappa=kappa)
        other = tsls(y, d, x, z, weights=7 * w, kappa=kappa)
        np.testing.assert_allclose(fit.cov, other.cov)
        if not kappa:
            np.testing.assert_allclose(fit.coef, ols(y, np.c_[x, d], weights=w).coef)
    a = np.c_[x, z, x]
    pred = Ridge().fit(a, y + 4 * x, w).predict(a)
    np.testing.assert_allclose(pred, Ridge().fit(a * 100, y + 4 * x, 5 * w).predict(a * 100))
    assert np.mean((pred - 4 * x) ** 2) < 0.4


def test_twoway_cluster_relabeling() -> None:
    i = np.arange(120)
    a, b = i // 6, (i % 6).astype(float)
    x, y = np.random.default_rng(42).normal(size=(2, len(i)))
    large = a + 2**53
    for groups in ((large, b), list(zip(large.tolist(), b.tolist(), strict=True))):
        fit = ols(y, x, absorb=(np.maximum(a, 1),), cluster=groups, vcov="twoway")
        assert fit.k == 20
        ref = ols(y, x, cluster=(a, b), vcov="twoway")
        actual = ols(y, x, cluster=groups, vcov="twoway")
        np.testing.assert_array_equal(actual.cov, ref.cov)
