import numpy as np
import pandas as pd
import pytest

import prodlift as pl


def test_prediction_sum() -> None:
    # Four pre-periods, centered residuals (1,-1,-1,1) orthogonal to time.
    f = pd.DataFrame(
        {
            "i": np.repeat([0, 1], 6),
            "t": list(range(6)) * 2,
            "y": [0, 1, 2, 3, 4, 5, 2, 2, 4, 8, 12, 14],
            "d": [0] * 10 + [1, 1],
        }
    )
    e = pl.geo.tbr(pl.Panel(f, "i", "t", "y", treated="d"), spend=3)
    expected = 6
    print(e.total.value, expected)
    assert e.total.value == pytest.approx(expected)
    assert e.iroas.value == pytest.approx(2)
    assert e.se == pytest.approx(np.sqrt(2 * (2 + 4 / 4 + 36 / 5)) / 2)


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
