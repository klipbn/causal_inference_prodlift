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
        bounds = confidence_sequence(m, sd, n, alpha=0.05, planned_n=5000)
        for q in bounds:
            if 0 <= q <= 1:
                assert log_mix - xlogy(k, q) - xlogy(n - k, 1 - q) >= log(1 / 0.05)
