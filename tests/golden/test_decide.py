from math import isclose
from statistics import NormalDist

import prodlift as lift


def test_gaussian_profit() -> None:
    e = lift.Effect("did", "y", "ATT", lift.Interval(1.2, 0, 2.4), se=0.6)
    d = lift.Decision(3, 7, 50, 3, min_effect=1)
    m = lift.decide.money(e, d, draws=999)
    expected = 1.2 * 3 * 7 * 3 - 50
    print(m.p50, expected)
    assert m.p50 == expected
    assert m.breakeven_effect == 50 / 63
    assert isclose(m.prob_positive, NormalDist().cdf((1.2 - 50 / 63) / 0.6), abs_tol=0.005)
    assert isclose(m.prob_worth, NormalDist().cdf(0.2 / 0.6), abs_tol=0.005)
    assert isclose(m.p10, NormalDist(m.p50, 0.6 * 63).inv_cdf(0.1))
