import numpy as np
import pandas as pd
import pytest

from prodlift import CrossSection, uplift


@pytest.mark.parametrize("budget", [9, 10, 11, None])
def test_narrow_profitable_group(budget):
    x = np.arange(2000)
    d = np.random.default_rng(314).integers(2, size=len(x))
    effect = 3 * (abs(x - 419) < 11)
    cs = CrossSection(pd.DataFrame({"x": x, "d": d, "y": d * effect}), "y", "d", ("x",))
    p = uplift.policy(cs, effect, cost=1, budget=budget, kind="tree", seed=0)
    for rows in (p.evaluation_rows, x):
        mask = p.assign(cs.data.iloc[rows])
        net = effect[rows][mask] - 1
        optimum = 2 * min(budget or len(rows), np.count_nonzero(effect[rows]))
        print(budget, len(rows), net.sum(), optimum)
        assert net.sum() >= 0.95 * optimum
        assert (net > 0).all()
    assert p.cost == 7 and p.share == 7 / 1000


@pytest.mark.parametrize("budget", [3, None])
def test_known_priority_and_held_out_outcomes(budget):
    x = np.zeros(200)
    d = np.tile([0, 1], 100)
    score = np.tile([0, 1, 4, 5], 50)
    frame = pd.DataFrame({"x": x, "d": d, "y": d * score})

    def fit(data):
        cs = CrossSection(data, "y", "d", ("x",))
        return uplift.policy(cs, score, cost=1, budget=budget, kind="tree")

    p = fit(frame)
    rows = p.evaluation_rows
    changed = frame.copy()
    changed.loc[rows, "y"] += 100 * d[rows]
    other = fit(changed)
    assert p.rules == other.rules
    np.testing.assert_array_equal(rows, other.evaluation_rows)
    mask = p.assign(frame.iloc[rows])
    np.testing.assert_array_equal(mask, other.assign(changed.iloc[rows]))
    assert p.value != other.value
    assert (score[rows][mask] > 1).all()
    batch = np.zeros((3, 1))
    assert p.assign(batch).all()
    assert p.assign(batch, score=[0, 1, 3]).tolist() == [False, False, True]


def test_callable_filters_without_competition():
    x = np.full(200, 2)
    d = np.tile([0, 1], 100)
    cs = CrossSection(pd.DataFrame({"x": x, "d": d, "y": d * x}), "y", "d", ("x",))
    p = uplift.policy(cs, lambda z: z[:, 0], cost=1, budget=4, kind="tree")
    assert p.assign([[0], [1], [2]]).tolist() == [False, False, True]
