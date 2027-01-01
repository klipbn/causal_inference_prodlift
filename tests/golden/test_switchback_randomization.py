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
    print(p, truth)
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
    print(p, truth)
    assert p == pytest.approx(truth, abs=0.01)


def test_balanced_carryover_exact_tail():
    import numpy as np

    plan = switchback.design(60, 1, 1, n_blocks=12, seed=0)
    d = plan.schedule[0]
    free = d[list(plan.starts[::2])]
    y = np.zeros(60)
    y[np.array(plan.starts[1::2]) + 1] = 2.0 * free - 1
    panel = Panel(
        pd.DataFrame({"i": 0, "t": range(60), "d": d, "y": y}), "i", "t", "y", treated="d"
    )
    from math import comb

    # Complement is feasible only when half the free blocks are treated.
    truth = (1 + int(free.sum() == 3)) / comb(6, int(free.sum()))
    for seed in range(3):
        check = switchback.randomization_test(panel, plan, 1, null="carryover", seed=seed)
        print(check.statistic, truth)
        assert check.statistic == truth
        assert check.status == "warn"
        assert check.params["power"] == 0
        assert check.params["min_p"] == truth
        assert "cannot reject" in check.text("en")
        assert "невозможно" in check.text("ru")
