import numpy as np
import pytest

from prodlift.stats.resample import bootstrap, permutation, uniform_band


def test_iid():
    rng = np.random.default_rng
    expected = rng(4).integers(0, 7, (50, 7)).mean(1)
    np.testing.assert_array_equal(bootstrap(np.mean, 7, draws=50, rng=rng(4)), expected)


def test_boundary():
    assert permutation(float, range(10000), 9999) == 0.0001
    assert permutation(float, range(10001), 10001) == 0.0001


def test_band_quantile():
    rng = np.random.default_rng
    z = rng(3).normal(size=(999, 2))
    q = np.quantile(abs(z).max(1), 0.95)
    lo, hi = uniform_band(np.diag([1, 2]), [0, 1], level=0.95, rng=rng(3))
    assert hi == pytest.approx([q, 1 + 2 * q])
    assert lo == pytest.approx([-q, 1 - 2 * q])


def test_crossed_effects_match_explicit_dummies():
    from prodlift.stats.linear import ols
    from prodlift.stats.resample import wild_cluster

    rng = np.random.default_rng(8)
    g = np.repeat(np.arange(8), 5)
    period = np.tile(np.arange(5), 8)
    x, y = rng.normal(size=(2, 40))
    explicit = ols(y, np.column_stack([x, np.eye(5)[period]]), cluster=g, vcov="cluster")
    within = ols(y, x, absorb=(period,), cluster=g, vcov="cluster")
    a, b = [wild_cluster(f, 0, rng=np.random.default_rng(1), draws=499) for f in (explicit, within)]
    assert a.statistic == pytest.approx(b.statistic)
    assert a.pvalue == b.pvalue
