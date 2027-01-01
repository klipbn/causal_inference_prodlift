import math
from decimal import Decimal, localcontext

import pytest
from scipy.stats import lognorm

from prodlift import Effect, Interval, bridge


def test_roi_moments() -> None:
    effect = Effect("experiment.mean", "sales", "total", Interval(120, 60, 180), se=30)
    mu, sigma = bridge.mmm.roi_prior(effect, 40)
    prior = lognorm(sigma, scale=math.exp(mu))
    expected = 120
    print(prior.mean() * 40, expected)
    assert prior.mean() * 40 == pytest.approx(expected, abs=1e-9)
    assert prior.std() * 40 == pytest.approx(30, abs=1e-9)


def test_roi_small_relative_error() -> None:
    effect = Effect("experiment.mean", "sales", "total", Interval(5000, 4999.98, 5000.02), se=0.01)
    mu, sigma = bridge.mmm.roi_prior(effect, 40)
    # Subtracting one from exp(sigma**2) loses precision for narrow priors.
    mean = 40 * math.exp(mu + sigma**2 / 2)
    sd = mean * math.sqrt(math.expm1(sigma**2))
    expected = 5000
    print(mean, expected)
    assert mean == pytest.approx(expected, abs=1e-9)
    assert sd == pytest.approx(0.01, abs=1e-9)


def test_roi_large_budget() -> None:
    effect = Effect(
        "experiment.mean", "sales", "total", Interval(1_500_000, 1_200_000, 1_800_000), se=150_000
    )
    mu, sigma = bridge.mmm.roi_prior(effect, 500_000)
    prior = lognorm(sigma, scale=math.exp(mu))
    expected = 1500000
    print(prior.mean() * 500000, expected)
    assert prior.mean() * 500_000 == pytest.approx(expected, abs=1e-9)
    assert prior.std() * 500_000 == pytest.approx(150_000, abs=1e-9)


def test_roi_high_revenue() -> None:
    effect = Effect(
        "experiment.mean", "sales", "total", Interval(4_800_000, 3_840_000, 5_760_000), se=480_000
    )
    mu, sigma = bridge.mmm.roi_prior(effect, 100_000)
    prior = lognorm(sigma, scale=math.exp(mu))
    expected = 48
    print(prior.mean(), expected)
    assert prior.mean() == pytest.approx(expected, abs=1e-9)
    assert prior.std() == pytest.approx(4.8, abs=1e-9)
    assert prior.mean() * 100_000 == pytest.approx(4_800_000, abs=1e-9)
    assert prior.std() * 100_000 == pytest.approx(480_000, abs=1e-9)
    with localcontext() as ctx:
        ctx.prec = 80
        variance = Decimal.from_float(sigma) ** 2
        mean = (Decimal.from_float(mu) + variance / 2).exp() * 100_000
        sd = mean * (variance.exp() - 1).sqrt()
        assert abs(mean - 4_800_000) <= Decimal("1e-9")
        assert abs(sd - 480_000) <= Decimal("1e-9")
