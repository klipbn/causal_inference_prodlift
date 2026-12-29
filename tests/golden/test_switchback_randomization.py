import pandas as pd
import pytest

from prodlift import Panel, switchback


@pytest.mark.parametrize("assignment,truth", [("balanced", 2 / 6), ("random", 2 / 16)])
def test_four_blocks(assignment, truth):
    plan = switchback.design(4, 1, 0, seed=7)
    from dataclasses import replace

    plan = replace(plan, assignment=assignment)
    d = plan.schedule[0]
    panel = Panel(
        pd.DataFrame({"i": 0, "t": range(4), "d": d, "y": d.astype(float)}),
        "i",
        "t",
        "y",
        treated="d",
    )
    # Only the observed vector and its complement attain the maximal centered score.
    p = switchback.randomization_test(panel, plan, draws=50000, seed=18).statistic
    assert p == pytest.approx(truth, abs=0.01)


@pytest.mark.parametrize("null,truth", [("carryover", 2 / 16), ("anticipation", 4 / 16)])
def test_two_blocks(null, truth):
    import numpy as np

    plan = switchback.design(4, 4, 0, n_blocks=2, assignment="random", seed=7)
    d = plan.schedule.astype(float)
    y = np.zeros_like(d)
    if null == "carryover":
        y[:, 2] = 2 * d[:, 0] - 1
    else:
        y[:, 1] = 2 * d[:, 2] - 1
    df = pd.DataFrame(
        {"i": np.repeat(range(4), 4), "t": np.tile(range(4), 4), "d": d.ravel(), "y": y.ravel()}
    )
    panel = Panel(df, "i", "t", "y", treated="d")
    # Four independent coins, two extreme signs. Pairwise inference doubles the tail.
    p = switchback.randomization_test(panel, plan, null=null, draws=50000, seed=18).statistic
    assert p == pytest.approx(truth, abs=0.01)
