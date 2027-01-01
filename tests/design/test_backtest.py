from dataclasses import replace

import pandas as pd
import pytest

import prodlift as lift
from prodlift.design import backtest


def test_grid_and_processes():
    panel = lift.sim.panel(n=6, periods=12, start=8, treated=1, staggered=False).data
    opts = {
        "horizon": 2,
        "n_treated": 2,
        "effects": (0.5,),
        "max_runs": 5,
        "seed": 23,
        "params": {"inference": "jackknife", "time_weights": False},
    }
    one = backtest(panel, "synth.sdid", **opts)
    df = panel.data.copy()
    df.loc[df.t >= 8, "y"] = 1e8
    two = backtest(replace(panel, data=df), "synth.sdid", jobs=2, **opts)
    pd.testing.assert_frame_equal(one.runs, two.runs)
    assert len(one.runs) == 10
    assert len(one.runs.drop_duplicates(["start", "treated"])) == 5
    assert one.size == one.power[0]
    assert one.bias == pytest.approx(one.runs.query("effect==0").estimate.mean())


def test_select():
    calls = []

    def select(y, units):
        calls.append(y.shape[1])
        return [i for i in range(5) if i not in units][:2]

    panel = lift.sim.panel(n=5, periods=12, start=8, treated=1, staggered=False).data
    b = backtest(panel, "synth.sdid", 2, min_pre=3, select=select, effects=(0, 0.2))
    assert sorted(calls) == [3] * 10 + [4] * 10 + [5] * 10 + [6] * 10
    assert b.size is None and b.power[0.2] is None and b.mde is None
    assert set(b.runs.min_p_value) == {1 / 3}
    with pytest.raises(lift.NotIdentified):
        backtest(panel, "synth.sdid", 9)
    with pytest.raises(lift.DataProblem):
        backtest(panel, "synth.sdid", 2, select=lambda y, u: u)


def test_missing_p_value():
    f = pd.DataFrame({"i": [1, 1, 2, 2, 3, 3, 4, 4], "t": [1, 2] * 4, "y": 10, "g": 0})
    p = lift.Panel(f, "i", "t", "y", cohort="g")
    b = backtest(p, "did.two_by_two", 1, n_treated=2, min_pre=1, effects=(0, 0.1))
    assert len(b.runs) == 12
    assert b.size is None and b.power[0.1] is None and b.mde is None
