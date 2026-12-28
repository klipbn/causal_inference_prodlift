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
