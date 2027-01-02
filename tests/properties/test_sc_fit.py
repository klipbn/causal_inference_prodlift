import numpy as np
import pandas as pd
import pytest

import prodlift as lift
from tests.compare import same


def panel() -> lift.Panel:
    df = pd.DataFrame(
        {
            "i": np.repeat([1, 2, 3], 5),
            "t": list(range(5)) * 3,
            "y": [0] * 5 + [2] * 5 + [1, 1, 99, 2, 6],
            "g": [0] * 10 + [2] * 5,
            "w": [1] * 14 + [3],
        }
    )
    return lift.Panel(df, "i", "t", "y", cohort="g", cohort_meaning="includes_launch", weight="w")


def test_history_and_launch() -> None:
    p = panel()
    r = lift.synth.sc(p, level=0.9, seed=9)
    x = p.arrays().Y[:, :2]
    s = lift.synth.sc(p, match="predictors", predictors=x, v=np.eye(2))
    np.testing.assert_allclose(r.tables["weights"].weight, [0.5, 0.5])
    pd.testing.assert_frame_equal(r.tables["weights"], s.tables["weights"])
    assert r.absolute.value == pytest.approx(4)
    assert r.tables["path"].launch.sum() == 1
    assert r.meta["effective_donors"] == pytest.approx(2)
    assert r.meta["in_hull"]
    assert r.level == 0.9 and r.meta["seed"] == 9
    assert same(lift.rerun(s, p), s)


def test_outside() -> None:
    p = panel()
    r = lift.synth.sc(p, match="predictors", predictors=[[0], [1], [2]], v=[[1]])
    assert not r.meta["in_hull"]
    assert any(c.status == "warn" and c.text("ru") != c.text("en") for c in r.checks)
    with pytest.raises(lift.DataProblem):
        lift.synth.sc(p, match="predictors", predictors=[[0], [1], [2]], v=[[-1]])
    with pytest.raises(lift.DataProblem):
        lift.synth.sc(lift.Panel(p.data.iloc[1:], "i", "t", "y", cohort="g"))


def test_placebo_uses_own_history_weights() -> None:
    from prodlift.synth._fit import prepare

    df = panel().data.copy()
    df.loc[df.i == 3, "g"] = 0
    df.loc[(df.i == 3) & (df.t == 0), ["y", "w"]] = [0, 3]
    df = pd.concat([df, df[df.i == 3].assign(i=4, g=2, w=1)], ignore_index=True)
    fit, _ = prepare(lift.Panel(df, "i", "t", "y", cohort="g", weight="w"))
    np.testing.assert_allclose(fit.placebo(2).weights, [0.875, 0.125])
