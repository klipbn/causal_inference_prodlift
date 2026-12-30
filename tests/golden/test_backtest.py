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
    expected = [-1, -1, 2]
    print(sorted(b.runs.estimate), expected)
    assert sorted(b.runs.estimate) == expected
    assert b.p_value(-2) == 0.5
    assert b.p_value(1) == 1
    assert b.p_value(3) == 0.25


def test_pair_placebos():
    from prodlift.synth import sdid

    # Donor changes 0, 1, 3, 8 give six pair vs complement differences.
    df = pd.DataFrame(
        [
            (i, t, delta if t == 3 else 0, 3 if i >= 4 else 0)
            for i, delta in enumerate([0, 1, 3, 8, 20, 20])
            for t in (1, 2, 3)
        ],
        columns=["i", "t", "y", "g"],
    )
    e = sdid(Panel(df, "i", "t", "y", cohort="g"), unit_weights=False, time_weights=False)
    expected = [-5, -3, -2, 2, 3, 5]
    print(sorted(e.tables["placebo"].att), expected)
    assert sorted(e.tables["placebo"].att) == expected
    assert e.p_value == 1 / 7
