"""Run explicitly in the Meridian CI job."""

import pytest
from meridian import backend
from meridian.model.prior_distribution import PriorDistribution

from prodlift import Effect, Interval, bridge


def test_meridian() -> None:
    effect = Effect("experiment.mean", "sales", "total", Interval(80, 60, 100), se=10)
    mu, sigma = bridge.mmm.roi_prior(effect, 40)
    mu, sigma = map(backend.np_float_dtype, (mu, sigma))
    prior = PriorDistribution(roi_m=backend.tfd.LogNormal(loc=mu, scale=sigma))
    assert float(prior.roi_m.mean()) == pytest.approx(2, abs=1e-9)
    assert float(prior.roi_m.stddev()) == pytest.approx(0.25, abs=1e-9)
