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


def test_roi_small_relative_error() -> None:
    effect = Effect("experiment.mean", "sales", "total", Interval(5000, 4999.98, 5000.02), se=0.01)
    mu, sigma = bridge.mmm.roi_prior(effect, 40)
    # Subtracting one from exp(sigma**2) loses precision for narrow priors.
    mean = 40 * math.exp(mu + sigma**2 / 2)
    sd = mean * math.sqrt(math.expm1(sigma**2))
    assert mean == pytest.approx(5000, abs=1e-9)
    assert sd == pytest.approx(0.01, abs=1e-9)


def test_roi_large_budget() -> None:
    effect = Effect(
        "experiment.mean", "sales", "total", Interval(1_500_000, 1_200_000, 1_800_000), se=150_000
    )
    mu, sigma = bridge.mmm.roi_prior(effect, 500_000)
    prior = lognorm(sigma, scale=math.exp(mu))
    assert prior.mean() * 500_000 == pytest.approx(1_500_000, abs=1e-9)
    assert prior.std() * 500_000 == pytest.approx(150_000, abs=1e-9)
