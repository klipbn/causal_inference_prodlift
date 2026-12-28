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
