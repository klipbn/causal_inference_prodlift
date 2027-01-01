import pytest

from prodlift.core.errors import DataProblem
from prodlift.stats.sequential import confidence_sequence


def test_location_scale():
    lo, hi = confidence_sequence(3, 2, 100, alpha=0.05, planned_n=1000)
    assert lo + hi == pytest.approx(6)
    assert hi - 3 == pytest.approx(2 * 0.3855054633530311)
    assert confidence_sequence(3, 2, 100, alpha=0.01, planned_n=1000)[1] > hi


@pytest.mark.parametrize(
    "sd,n,a,p", [(-1, 1, 0.05, 1), (1, 0, 0.05, 1), (1, 1, 1, 1), (1, 1, 0.05, 0)]
)
def test_invalid(sd, n, a, p):
    with pytest.raises(DataProblem):
        confidence_sequence(0, sd, n, alpha=a, planned_n=p)


@pytest.mark.parametrize("m", [0.0, 0.01, 0.5, 0.99, 1.0])
def test_contains_bernoulli_mixture(m):
    from math import log

    from scipy.special import betaln, xlogy

    n = 100
    k = round(n * m)
    log_mix = betaln(k + 0.5, n - k + 0.5) - betaln(0.5, 0.5)
    for divisor in (n, n - 1):
        sd = (m * (1 - m) * n / divisor) ** 0.5
        bounds = confidence_sequence(m, sd, n, alpha=0.05, planned_n=5000, binary_bounds=(0, 1))
        lo, hi = bounds
        assert lo <= m <= hi
        assert (lo == 0) == (k == 0)
        assert (hi == 1) == (k == n)
        for q in bounds:
            assert 0 <= q <= 1
            if 0 < q < 1:
                assert log_mix - xlogy(k, q) - xlogy(n - k, 1 - q) == pytest.approx(
                    log(1 / 0.05), abs=1e-9
                )


@pytest.mark.parametrize("mean", [-4, 0, 1, 2])
def test_zero_variance(mean):
    assert confidence_sequence(mean, 0, 100, alpha=0.05, planned_n=5000) == (
        -float("inf"),
        float("inf"),
    )


def test_no_implicit_binary_mode():
    lo, hi = confidence_sequence(0.01, 0.099498743710662, 100, alpha=0.05, planned_n=5000)
    assert confidence_sequence(
        2.01, 0.099498743710662, 100, alpha=0.05, planned_n=5000
    ) == pytest.approx((2 + lo, 2 + hi))


@pytest.mark.parametrize("bounds", [(1, 1), (1, 0), (0, float("inf")), (0, 3), (2, 3)])
def test_invalid_binary(bounds):
    with pytest.raises(DataProblem):
        confidence_sequence(0.5, 0.5, 100, alpha=0.05, planned_n=5000, binary_bounds=bounds)
