import numpy as np
import pandas as pd
import pytest

from prodlift import Panel, refute, rerun, switchback
from tests.compare import same


def test_washout():
    plan = switchback.design(800, 1, 2, n_blocks=200)
    d = plan.schedule[0] ^ plan.schedule[0, 0]
    active = np.maximum.reduce([np.roll(d, j) for j in range(3)])
    y = 4 * active + np.random.default_rng(9).normal(size=len(d))
    p = Panel(
        pd.DataFrame({"i": 0, "t": range(len(d)), "d": d, "y": y}), "i", "t", "y", treated="d"
    )
    e = switchback.effect(
        p, 0, "regression", starts=plan.starts, assignment="balanced", covariates=False
    )
    assert e.absolute.value == pytest.approx(y[d].mean() - y[~d].mean())
    assert e.absolute.high < 4
    assert refute.run(e, p).checks[0].status == "fail"
    washed = rerun(e, p, carryover=2, covariates=True)
    assert washed.absolute.low < 4 < washed.absolute.high


def test_cluster_replay_and_schedule():
    from prodlift import DataProblem, Effect

    d = np.repeat([0, 1, 0, 1] * 5, 4)
    df = pd.DataFrame({"i": 0, "g": 0, "t": range(80), "d": d, "y": d + np.sin(np.arange(80))})
    p = Panel(
        pd.concat([df, df.assign(i=1)], ignore_index=True), "i", "t", "y", treated="d", cluster="g"
    )
    e = switchback.effect(p, starts=tuple(range(0, 80, 4)), seed=16)
    assert e.n["blocks"] == 20
    assert same(rerun(Effect.from_json(e.to_json()), p), e)
    with pytest.raises(DataProblem):
        switchback.effect(p, starts=(0, 8))


def test_random_reversals_only():
    from prodlift import Study, sim

    p = sim.panel(20, 30, switchback=True).data
    assert Study(p, question="Lift?", assignment="random").plan().recommended == "switchback.effect"
