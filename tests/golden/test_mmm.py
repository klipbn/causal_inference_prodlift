import math

import pytest
from scipy.stats import lognorm

from prodlift import Effect, Interval, bridge


def test_roi_moments() -> None:
    effect = Effect("experiment.mean", "sales", "total", Interval(120, 60, 180), se=30)
    mu, sigma = bridge.mmm.roi_prior(effect, 40)
    prior = lognorm(sigma, scale=math.exp(mu))
    assert prior.mean() * 40 == pytest.approx(120, abs=1e-9)
    assert prior.std() * 40 == pytest.approx(30, abs=1e-9)
