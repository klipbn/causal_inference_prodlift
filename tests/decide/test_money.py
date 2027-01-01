from math import inf, nan

import numpy as np
import pytest

import prodlift as lift


def test_inputs() -> None:
    e = lift.Effect("did", "y", "ATT", lift.Interval(1, -0.96, 2.96))
    d = lift.Decision(lift.Normal(2, 0.5), lift.Uniform(1, 3), lift.Triangular(1, 2, 4))
    m = lift.decide.money(e, d, seed=7)
    assert np.array_equal(m.draws, lift.decide.money(e, d, seed=7).draws)
    assert not np.array_equal(m.draws, lift.decide.money(e, d, seed=8).draws)
    assert m.expected_loss == pytest.approx(np.maximum(-m.draws, 0).mean())
    assert lift.decide.money(e, lift.Decision(1, 1)).prob_positive == pytest.approx(
        0.84134, abs=0.0001
    )


@pytest.mark.parametrize("se", [None, inf, nan])
def test_unknown(se: float | None) -> None:
    e = lift.Effect("did", "y", "ATT", lift.Interval(10, -inf, inf), se=se, claim=lift.Claim.CAUSAL)
    d = lift.Decision(1, 1)
    m = lift.decide.money(e, d)
    assert np.isnan(m.prob_positive)
    assert lift.decide.verdict(e, m, d).code == "more_data"


def test_exact() -> None:
    e = lift.Effect("did", "y", "ATT", lift.Interval(2, 2, 2), se=0)
    m = lift.decide.money(e, lift.Decision(1, 1, 2, min_effect=2))
    assert (m.prob_positive, m.prob_worth, m.expected_loss) == (0, 1, 0)


def test_gaussian_inputs_and_constant_cost() -> None:
    e = lift.Effect("did", "y", "ATT", lift.Interval(2, 2, 2), se=0)
    d = lift.Decision(lift.Normal(2, 1), 3, 12)
    m = lift.decide.money(e, d, draws=200_000, seed=12)
    assert m.prob_positive == pytest.approx(0.5, abs=0.005)
    assert m.p90 == pytest.approx(7.6893, abs=0.1)
