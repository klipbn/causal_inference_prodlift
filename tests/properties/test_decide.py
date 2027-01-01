import pytest

import prodlift as lift


def test_decay() -> None:
    e = lift.Effect("did", "y", "ATT", lift.Interval(2, 2, 2))
    for h in (1, 3, 100):
        m = lift.decide.money(e, lift.Decision(3, 4, 5, h, 2))
        assert m.p50 == pytest.approx(24 * (1 - 0.5 ** (h / 2)) / (1 - 0.5**0.5) - 5)
