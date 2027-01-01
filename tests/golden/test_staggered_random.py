"""Hand calculation for the two-wave Lin special case."""

from fractions import Fraction

import numpy as np
import pandas as pd
import pytest
from scipy.stats import t as student

import prodlift as lift


def test_two_waves() -> None:
    # Within-arm slopes 1 and 3 give beta=2. Mean gaps are 1 and 5.
    x = np.array([1, 2, 3, 0, 1, 2])
    y = np.array([7, 5, 9, 0, 0, 6])
    df = pd.DataFrame(
        {
            "i": np.repeat(np.arange(6), 3),
            "t": [0, 1, 2] * 6,
            "d": [0, 1, 1] * 3 + [0, 0, 1] * 3,
            "y": np.column_stack((x, y, 100 * x)).ravel(),
        }
    )
    panel = lift.Panel(df, "i", "t", "y", treated="d")
    result = lift.did.staggered_random(panel)
    expected = 3
    print(result.absolute.value, expected)
    assert result.absolute.value == pytest.approx(expected)
    # Histories -1, 0, 1 around the arm means have leverage 1/4, 0, 1/4. The gap of 1
    # moves the unit weights from 1/3 to 1/3 + 1/4 and 1/3 - 1/4. The residuals of an
    # arm are 2, -2 and 0, and the zero belongs to the weight 1/12.
    free = 1 - Fraction(1, 3) - Fraction(1, 4)
    arm = Fraction(7, 12) ** 2 * 4 / free + Fraction(1, 3) ** 2 * 4 / Fraction(2, 3)
    assert 2 * arm == Fraction(118, 15)
    assert result.se == pytest.approx(float(2 * arm) ** 0.5)
    # Six units less two arm means and one slope.
    half = student.ppf(0.975, 3) * result.se
    assert result.absolute.high == pytest.approx(expected + half)
