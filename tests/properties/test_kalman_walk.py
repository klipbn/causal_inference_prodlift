import numpy as np

from prodlift.stats.kalman import fit


def test_missing_walk():
    y = [np.nan, 10, 11, np.nan, 13, 14, 15, np.nan]
    model = fit(y)
    mean, se = model.forecast(3)
    # Four innovations over gaps 1,2,1,1. No density for the diffuse level.
    q = 5 / 4
    np.testing.assert_allclose(model.loglike, -0.5 * (4 * (np.log(2 * np.pi * q) + 1) + np.log(2)))
    np.testing.assert_allclose(mean, 15)
    np.testing.assert_allclose(se**2, q * np.arange(2, 5))
