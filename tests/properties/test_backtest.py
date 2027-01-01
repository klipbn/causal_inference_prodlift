import numpy as np

import prodlift as lift
from prodlift.design import backtest


def test_shift():
    p = lift.sim.panel(n=8, treated=1, staggered=False).data
    b = backtest(p, "synth.sdid", 3, max_runs=10, effects=(0, 0.3))
    r = b.runs
    np.testing.assert_allclose(
        r.estimate.to_numpy()[1::2] - r.estimate.to_numpy()[::2],
        r.truth.to_numpy()[1::2],
        atol=1e-10,
    )


def test_pair_placebo_resolution():
    p = lift.sim.panel(n=6, periods=12, start=8, treated=1, staggered=False).data
    b = backtest(p, "synth.sdid", 2, n_treated=2, effects=(0, 0.5), max_runs=1)
    assert b.runs.min_p_value.tolist() == [1 / 7] * 2
    assert b.runs.p_value.iloc[1] == 1 / 7
    assert b.size is b.mde is None
    assert b.power == {0: None, 0.5: None}
