import pandas as pd

from prodlift import Panel
from prodlift.design import backtest


def test_exact_ranks():
    # The three post changes 2, 0, 0 imply DiD estimates 2, -1, -1.
    df = pd.DataFrame(
        {"i": [1] * 3 + [2] * 3 + [3] * 3, "t": [1, 2, 3] * 3, "y": [0, 0, 2] + [0] * 6, "g": 0}
    )
    b = backtest(
        Panel(df, "i", "t", "y", cohort="g"),
        "synth.sdid",
        1,
        effects=(0,),
        params={"time_weights": False, "unit_weights": False},
    )
    assert sorted(b.runs.estimate) == [-1, -1, 2]
    assert b.p_value(-2) == 0.5
    assert b.p_value(1) == 1
    assert b.p_value(3) == 0.25
