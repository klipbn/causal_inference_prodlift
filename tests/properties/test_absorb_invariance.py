import numpy as np

from prodlift.stats.demean import absorb


def test_fixed_effect_shifts_and_rescaling() -> None:
    rng = np.random.default_rng(787)
    unit, period = np.nonzero(rng.random((60, 9)) < 0.6)
    w = rng.uniform(0.1, 2, len(unit))
    x = rng.normal(size=len(unit))
    residual = absorb(x, (unit, period), w)
    shifted = x + rng.normal(size=60)[unit] + rng.normal(size=9)[period] + 1e6
    actual = absorb(shifted, (period, unit), 15 * w)
    np.testing.assert_allclose(actual, residual, atol=1e-8, rtol=0)
    np.testing.assert_allclose(absorb(residual, (unit, period), w), residual, atol=1e-9)


def test_small_weighted_slope() -> None:
    unit = [0, 0, 1, 1, 2]
    period = np.array([0, 1, 0, 1, 1])
    w = np.arange(1.0, 6.0)
    x = 1e-10 * np.array([0, 1, 1, 1, 0])
    y = x + 1e-10 * period
    rx, ry = absorb(np.column_stack((x, y)), (unit, period), w).T
    beta = (rx * w) @ ry / ((rx * w) @ rx)
    np.testing.assert_allclose(beta, 1, atol=1e-8, rtol=0)


def test_independent_column_scales() -> None:
    rng = np.random.default_rng(7)
    i, t = np.nonzero(rng.random((40, 8)) < 0.5)
    w = rng.uniform(0.1, 2, len(i))
    v = rng.normal(size=(len(i), 3))
    scales = np.array([1e7, 1e-10, 1])
    d = np.column_stack((i[:, None] == np.unique(i), t[:, None] == np.unique(t)))
    root = np.sqrt(w[:, None])
    expected = v - d @ np.linalg.lstsq(d * root, v * root, rcond=None)[0]
    actual = absorb(v * scales, (i, t), w) / scales
    np.testing.assert_allclose(actual, expected, atol=1e-8, rtol=0)


def test_fully_explained_weighted_column() -> None:
    rng = np.random.default_rng(7)
    i, t = np.nonzero(rng.random((40, 8)) < 0.5)
    x = rng.normal(size=40)[i]
    w = rng.uniform(0.1, 2, len(i))
    np.testing.assert_allclose(absorb(x, (i, t), w), 0, atol=1e-12)
