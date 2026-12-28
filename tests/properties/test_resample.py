import numpy as np

from prodlift.stats.resample import bootstrap, uniform_band


def test_whole_clusters():
    rows = bootstrap(
        lambda i: np.bincount(i, minlength=5),
        5,
        clusters=list("aabbb"),
        rng=np.random.default_rng(5),
    )
    assert set(map(tuple, rows)) == {(2, 2, 0, 0, 0), (1, 1, 1, 1, 1), (0, 0, 2, 2, 2)}


def test_shared_multipliers():
    x = np.arange(-5, 6)[:, None]
    lo, hi = uniform_band(x * [1, -2, 0], [1, 3, 5], level=0.95, rng=np.random.default_rng(2))
    np.testing.assert_allclose(hi + lo, [2, 6, 10])
    np.testing.assert_allclose(hi - lo, (hi[0] - lo[0]) * np.array([1, 2, 0]))
