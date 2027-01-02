import numpy as np
import pandas as pd
import pytest

import prodlift as pl


def _predict(history: list[int]) -> pl.Effect:
    """Regress four treated totals on time, then compare 12 and 14 with the forecast."""
    f = pd.DataFrame(
        {
            "i": np.repeat([0, 1], 6),
            "t": list(range(6)) * 2,
            "y": [0, 1, 2, 3, 4, 5, *history, 12, 14],
            "d": [0] * 10 + [1, 1],
        }
    )
    return pl.geo.tbr(pl.Panel(f, "i", "t", "y", treated="d"), spend=3)


def test_prediction_sum() -> None:
    # Residuals (-1,3,-3,1) from 1+2t alternate, so the independent formula holds.
    e = _predict([0, 6, 2, 8])
    expected = 6
    print(e.total.value, expected)
    assert e.total.value == pytest.approx(expected)
    assert e.iroas.value == pytest.approx(2)
    leverage = 2 + 4 / 4 + 36 / 5
    assert e.se == pytest.approx(np.sqrt(20 / 2 * leverage) / 2)
    # Student quantile with two degrees of freedom.
    assert e.total.high == pytest.approx(6 + 4.30265273 * np.sqrt(10 * leverage))
    # Residuals (1,-1,-1,1) alternate less than independent errors around a trend would.
    e = _predict([2, 2, 4, 8])
    assert e.total.value == pytest.approx(expected)
    assert e.se > np.sqrt(4 / 2 * leverage) / 2


def test_trimmed_location() -> None:
    f = pd.DataFrame(
        {
            "pair": list(range(6)) * 2,
            "d": [0] * 6 + [1] * 6,
            "y": [0] * 6 + [-100, 1, 2, 4, 5, 50],
            "x": [0] * 6 + [1] * 6,
        }
    )
    trial = pl.Trial(f, "d", 0, (pl.Mean("y", "y"), pl.Mean("x", "x")), strata="pair")
    e = pl.geo.trimmed_match(trial, "y", "x", trim=0.15)
    expected = 3
    print(e.absolute.value, expected)
    assert e.absolute.value == pytest.approx(expected)
    # Winsorized residuals (-2,-2,-1,1,2,2), t(3).
    assert e.absolute.high == pytest.approx(3 + 3.182446305 * np.sqrt(18 / 12))
