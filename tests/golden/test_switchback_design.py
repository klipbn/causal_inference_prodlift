import numpy as np
import pandas as pd
import pytest

from prodlift import Panel, switchback


def test_theorem_two_and_normal_mde():
    # Bojinov et al., theorem 2, T=12 and m=2.
    assert switchback.design(12, 3, 2).starts == (0, 4, 6, 8)
    # Orthogonal to intercept and trend, residual SS=4, df=2.
    df = pd.DataFrame({"i": 0, "t": range(4), "y": [1, -1, -1, 1], "d": 0})
    plan = switchback.design(8, 1, 0, Panel(df, "i", "t", "y", treated="d"))
    expected = 2.801585218112968
    print(plan.mde, expected)
    assert plan.mde == pytest.approx(expected, abs=1e-10)
    assert np.sum(plan.schedule) == 4


def test_shared_shock_penalty():
    # Two markets with 2 and 6 units. All units share their market shock.
    # Variance = (4/8) * 2 * ((2/8)^2 + (6/8)^2) = 5/8.
    df = pd.DataFrame(
        {
            "i": np.repeat(np.arange(8), 4),
            "g": np.repeat([0, 1], [8, 24]),
            "t": np.tile(np.arange(4), 8),
            "y": np.tile([1, -1, -1, 1], 8),
            "d": 0,
        }
    )
    history = Panel(df, "i", "t", "y", treated="d", cluster="g")
    plan = switchback.design(8, 2, 0, history)
    expected = 2.801585218112968 * (5 / 8) ** 0.5
    print(plan.floor, expected)
    assert plan.floor == pytest.approx(expected, abs=1e-10)
    assert plan.mde == plan.floor
