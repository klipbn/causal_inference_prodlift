import numpy as np
import pandas as pd

import prodlift as lift


def test_reversals() -> None:
    d = np.array([[0, 0, 1, 0], [0, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 1]])
    y = 6 * d + d[:, [0]] * np.arange(4) * 10
    df = pd.DataFrame(
        {
            "i": np.repeat(np.arange(4), 4),
            "t": np.tile(np.arange(4), 4),
            "y": y.ravel(),
            "d": d.ravel(),
        }
    )
    panel = lift.Panel(df, "i", "t", "y", treated="d")
    e = lift.did.switchers(panel, horizon=1)
    assert e.absolute.value == 3
    np.testing.assert_allclose(e.tables["event"].att, [0, 6, 3])
    assert lift.did.switchers(panel, placebo=0).absolute.value == 6


def test_weighted_launch() -> None:
    g = np.repeat([0, 2, 3], [9, 4, 7])
    i, t = np.repeat(np.arange(len(g)), 4), np.tile(np.arange(1, 5), len(g))
    df = pd.DataFrame(
        {"i": i, "t": t, "g": g[i], "y": np.random.default_rng(10).normal(size=len(i))}
    )
    panel = lift.Panel(df, "i", "t", "y", cohort="g")
    cells = lift.did.att_gt(panel).tables["group_time"]
    launch = cells[cells.group == cells.t].sort_values("t")
    np.testing.assert_allclose(
        lift.did.switchers(panel).absolute.value, np.average(launch.att, weights=[4, 7]), rtol=1e-12
    )


def test_dose_deciles() -> None:
    i, t = np.repeat(np.arange(120), 2), np.tile([0, 1], 120)
    x = np.maximum(i - 19, 0)
    df = pd.DataFrame({"i": i, "t": t, "x": x, "d": t * (x > 0), "y": t * (2 * x + 4)})
    panel = lift.Panel(df.sample(frac=1, random_state=7), "i", "t", "y", treated="d")
    e = lift.did.continuous(panel, dose="x")
    table = e.tables["dose"]
    assert len(table) == 10
    np.testing.assert_allclose(table.att, 2 * table.dose)
    assert e.absolute.value == 101
