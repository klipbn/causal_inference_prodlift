import numpy as np
import pandas as pd
import pytest

from prodlift import DataProblem, Panel, switchback


@pytest.mark.parametrize("budget", [None, 20])
def test_imbalance_at_fixed_randomizations(budget):
    rng = np.random.default_rng(11)
    groups = np.repeat(np.arange(4), [90, 4, 3, 3])
    y = rng.normal(size=(4, 100))[groups] + rng.normal(size=(100, 100))
    df = pd.DataFrame(
        {
            "i": np.repeat(range(100), 100),
            "t": np.tile(range(100), 100),
            "g": np.repeat(groups, 100),
            "y": y.ravel(),
            "d": 0,
        }
    )
    history = Panel(df, "i", "t", "y", treated="d", cluster="g")
    a, b = [switchback.design(t, 4, 0, history, n_blocks=budget, lang="ru") for t in (80, 160)]
    assert 0.95 * a.mde < b.mde < a.mde
    assert 0.95 * a.mde < a.floor <= b.mde
    assert "неравн" in a.reason.lower()
    assert a.n_blocks == b.n_blocks
    assert ("n_blocks" in a.reason) == (budget is None)
    expanded = switchback.design(160, 4, 0, history, n_blocks=160)
    assert expanded.floor < b.floor


def test_schedule():
    a = switchback.design(25, 5, 2)
    assert a.schedule.shape == (5, 25) and a.mde is None
    assert np.all(a.schedule[:, a.starts].sum(axis=1) == 5)
    b = switchback.design(25, 5, 2, assignment="random", seed=3)
    assert not np.array_equal(a.schedule, b.schedule)
    assert np.array_equal(
        b.schedule, switchback.design(25, 5, 2, assignment="random", seed=3).schedule
    )
    for start, end in zip(a.starts, (*a.starts[1:], 25), strict=True):
        assert (a.schedule[:, start:end] == a.schedule[:, [start]]).all()


@pytest.mark.parametrize("args", [(7, 3, 2), (10, 0, 0), (12, 3, -1), (1, 1, 0)])
def test_invalid(args):
    with pytest.raises(DataProblem):
        switchback.design(*args)


def test_fractional_cluster_mass_and_singleton_variance() -> None:
    from prodlift.switchback.design import _components

    df = pd.DataFrame({"i": 0, "t": range(4), "y": [1, -1, -1, 1], "d": 0, "w": 0.375})
    history = Panel(df, "i", "t", "y", treated="d", weight="w")
    mass, shared, micro = _components(history, 1, None)
    for result, expected in zip((mass, shared, micro), (0.375, 0.0, 2.0), strict=True):
        np.testing.assert_array_equal(result, np.array([expected]), strict=True)
