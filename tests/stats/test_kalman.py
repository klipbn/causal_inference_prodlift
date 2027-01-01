import numpy as np
import pytest

from prodlift.core.errors import DataProblem
from prodlift.stats.kalman import fit


def test_trend_season_and_regression():
    rng = np.random.default_rng(8)
    t = np.arange(72)
    x = rng.normal(size=(72, 2))
    y = 3 * t + np.array([1, -5, 7, -3])[t % 4] + x @ [2, -1] + rng.normal(scale=0.05, size=72)
    y[[0, 11, 33]] = np.nan
    model = fit(y[:-8], x[:-8], level="trend", season=4)
    mean, se = model.forecast(8, x[-8:])
    np.testing.assert_allclose(mean, y[-8:], atol=0.3)
    assert (se > 0).all()
    with pytest.raises(DataProblem):
        model.forecast(8)


@pytest.mark.parametrize("kwargs", [{"season": 1}, {"level": "bad"}, {"X": [0, 1]}])
def test_invalid(kwargs):
    with pytest.raises(DataProblem):
        fit([1, 2, 1, 3], **kwargs)


def test_slope_shocks_accumulate():
    model = fit(np.arange(16.0) ** 2, level="trend")
    mean, se = model.forecast(4)
    np.testing.assert_allclose(mean, 225 + 29 * np.arange(1, 5))
    # Second differences are two. Each slope shock persists in later levels.
    np.testing.assert_allclose(se**2, 4 * np.cumsum(np.arange(1, 5) ** 2))


def test_changing_seasonal_amplitude():
    y = np.tile([2.0, -1.0, -1.0], 8) * np.repeat(np.arange(8.0), 3)
    model = fit(y, season=3)
    mean, se = model.forecast(4)
    assert model.params["sigma2.seasonal"] > 0
    np.testing.assert_allclose(mean[1:3], -7)
    assert mean[0] == pytest.approx(mean[3])
    assert se[3] > se[0]
