import numpy as np
import pandas as pd
import pytest

from prodlift import Panel, sim, switchback


def test_independent_assignments_help():
    history = sim.panel(n=12, effect=0).data
    a, b = [switchback.design(t, 12, 0, history) for t in (40, 80)]
    assert abs(a.mde / b.mde - 2**0.5) < 1e-10


@pytest.mark.parametrize("sizes,days", [([49, 48, 2, 1], 80), ([90, 4, 3, 3], 10)])
def test_doubling_density_versus_independent_blocks(sizes, days):
    groups = np.repeat(np.arange(len(sizes)), sizes)
    df = pd.DataFrame(
        {
            "i": np.repeat(np.arange(len(groups)), 4),
            "g": np.repeat(groups, 4),
            "t": np.tile(np.arange(4), len(groups)),
            "y": np.tile([1, -1, -1, 1], len(groups)),
            "d": 0,
        }
    )
    history = Panel(df, "i", "t", "y", treated="d", cluster="g")
    short, long = [switchback.design(t, 4, 0, history, lang="en") for t in (days, 2 * days)]
    assert 0.95 * short.mde < long.mde <= short.mde
    # Equal-length pairs offset the design effect relative to one equal-market pair.
    penalty = 1 + np.var(sizes) / np.mean(sizes) ** 2
    assert short.n_blocks == long.n_blocks == 2 * np.ceil(penalty)
    shares = np.array(sizes) / sum(sizes)
    if days % short.n_blocks == 0:
        shared = np.sum(shares[np.array(sizes) > 1] ** 2)
        assert short.floor == pytest.approx(
            2.801585218112968 * np.sqrt(8 * shared / short.n_blocks)
        )
    print(sizes, short.n_blocks, short.mde, long.mde)
    assert "unequal" in short.reason.lower() and "n_blocks" in short.reason
    first, second = [switchback.design(t, 4, 0, history, n_blocks=t) for t in (days, 2 * days)]
    assert first.mde == pytest.approx(second.mde * 2**0.5)
