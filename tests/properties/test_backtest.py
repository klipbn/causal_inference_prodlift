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
