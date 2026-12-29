import pandas as pd
import pytest

from prodlift import DataProblem, Panel, switchback


@pytest.mark.parametrize("null", ["effect", "carryover", "anticipation"])
def test_replay(null):
    plan = switchback.design(35, 1, 1, n_blocks=7, seed=42)
    d = plan.schedule[0]
    df = pd.DataFrame({"i": 0, "t": range(35), "d": d, "y": range(35)})

    def run(data):
        return switchback.randomization_test(
            Panel(
                pd.concat(
                    [data, pd.DataFrame({"i": [0], "t": -1, "d": False, "y": 0})], ignore_index=True
                ),
                "i",
                "t",
                "y",
                treated="d",
            ),
            plan,
            1,
            null=null,
            seed=3,
        )

    check = run(df)
    assert check == run(df.assign(y=df.y + 100))
    assert check.text("ru") != check.text("en")
    with pytest.raises(DataProblem):
        run(df.assign(d=~d))


@pytest.mark.parametrize("null", ["effect", "anticipation"])
def test_sharp_signal(null):
    import numpy as np

    plan = switchback.design(24, 32, 0, n_blocks=12, seed=9)
    d = plan.schedule.astype(float)
    y = d.copy()
    if null == "anticipation":
        y[:, :-1] = d[:, 1:]
        y[:, 0] = 0
    df = pd.DataFrame(
        {"i": np.repeat(range(32), 24), "t": np.tile(range(24), 32), "y": y.ravel(), "d": d.ravel()}
    )
    panel = Panel(df, "i", "t", "y", treated="d")
    assert switchback.randomization_test(panel, plan, null=null).status == "fail"
