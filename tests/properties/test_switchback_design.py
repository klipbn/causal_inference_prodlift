from itertools import permutations

import numpy as np
import pandas as pd
import pytest

from prodlift import Panel, sim, switchback


def test_independent_assignments_help():
    history = sim.panel(n=12, effect=0).data
    a, b = [switchback.design(t, 12, 0, history) for t in (40, 80)]
    assert abs(a.mde / b.mde - 2**0.5) < 1e-10


def _shared_history(sizes: list[int]) -> Panel:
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
    return Panel(df, "i", "t", "y", treated="d", cluster="g")


@pytest.mark.parametrize("sizes,days", [([49, 48, 2, 1], 80), ([90, 4, 3, 3], 10)])
def test_doubling_density_versus_independent_blocks(sizes, days):
    history = _shared_history(sizes)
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


@pytest.mark.parametrize("sizes,blocks", [([98, 2], 4), ([90, 4, 3, 3], 8)])
def test_shared_shock_floor_across_horizons(sizes, blocks):
    history = _shared_history(sizes)
    shares = np.array(sizes) / sum(sizes)
    expected = 2.801585218112968 * np.sqrt(8 * (shares**2).sum() / blocks)
    # Simulate independent market-block shocks, then compare arm means.
    rng = np.random.default_rng(77)
    shocks = rng.normal(scale=np.sqrt(2), size=(5000, len(sizes), blocks))
    for days in (80, 160):
        plan = switchback.design(days, len(sizes), 0, history, lang="en")
        assert plan.n_blocks == blocks
        assert "unequal" in plan.reason.lower() and "n_blocks" in plan.reason
        assert plan.mde == pytest.approx(expected, abs=1e-10)
        assert plan.floor == pytest.approx(expected, abs=1e-10)
        treatment = plan.schedule[:, plan.starts]
        differences = np.where(treatment, shocks, -shocks).mean(axis=2) * 2
        empirical = 2.801585218112968 * (differences @ shares).std(ddof=1)
        print(sizes, days, plan.mde, empirical)
        assert plan.mde == pytest.approx(empirical, rel=0.1)
        expanded = switchback.design(days, len(sizes), 0, history, n_blocks=2 * blocks)
        assert expanded.mde == pytest.approx(expected / np.sqrt(2), abs=1e-10)


@pytest.mark.parametrize("sizes", [(2, 7, 12, 23), (2, 3, 6, 23)])
def test_exact_budget_boundaries_are_permutation_invariant(sizes):
    # J/J_eff is exactly 3/2 (inclusive threshold) or 2 (integer pair count).
    for order in permutations(sizes):
        history = _shared_history(list(order))
        for days in (80, 160):
            plan = switchback.design(days, 4, 0, history)
            assert plan.n_blocks == 4, order
            expected = 2.801585218112968 * np.sqrt(2 * sum(x**2 for x in sizes)) / sum(sizes)
            assert plan.mde == pytest.approx(expected, abs=1e-10)


def test_budget_resolves_adjacent_float_masses():
    from prodlift.switchback.design import _budget_pairs

    assert _budget_pairs(np.array([2, 7, 12, np.nextafter(23.0, 0)])) == 0
    assert _budget_pairs(np.array([2, 3, 6, np.nextafter(23.0, np.inf)])) == 3
