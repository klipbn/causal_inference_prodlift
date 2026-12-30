"""Hand calculation for the two-wave Lin special case."""

import numpy as np
import pandas as pd
import pytest

import prodlift as lift


def test_two_waves() -> None:
    # Within-arm slopes 1 and 3 give beta=2. Mean gaps are 1 and 5.
    # Residual sums of squares 8 and 8 give variance 2*8/(3*2).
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
    assert result.se == pytest.approx(np.sqrt(8 / 3))
