import numpy as np
import pandas as pd
import pytest

from prodlift import CrossSection, uplift


@pytest.mark.parametrize("budget, capacity", [(501, 250), (21, 10)])
@pytest.mark.parametrize("direction", [1, -1])
def test_optimum(budget, capacity, direction):
    rng = np.random.default_rng(89)
    x = rng.normal(size=2000)
    d = rng.integers(2, size=len(x))
    effect = direction * x
    cs = CrossSection(
        pd.DataFrame({"x": x, "d": d, "y": effect * d + rng.normal(size=len(x))}), "y", "d", ("x",)
    )
    net = 10 * effect - 2
    for kind in ("threshold", "tree"):
        p = uplift.policy(cs, effect, value=10, cost=2, budget=budget, kind=kind)
        for rows in (np.arange(len(x)), p.evaluation_rows):
            mask = p.assign(cs.data.iloc[rows])
            ratio = net[rows][mask].sum() / np.sort(net[rows])[-capacity:].sum()
            print(kind, len(rows), ratio)
            assert ratio >= 0.95 and mask.sum() <= capacity


@pytest.mark.parametrize("kind", ["threshold", "tree"])
def test_budget_with_tied_maximum(kind):
    x = np.tile([0, 1, 0, 1], 500)
    d = np.tile([0, 0, 1, 1], 500)
    effect = 2 + 9 * x
    cs = CrossSection(pd.DataFrame({"x": x, "d": d, "y": d * effect}), "y", "d", ("x",))
    p = uplift.policy(cs, effect, cost=1, budget=100, kind=kind)
    for rows in (p.evaluation_rows, np.arange(len(x))):
        mask = p.assign(cs.data.iloc[rows])
        gain = (effect[rows][mask] - 1).sum()
        print(kind, len(rows), gain)
        assert mask.sum() == 100
        assert gain == 1000


@pytest.mark.parametrize("kind", ["threshold", "tree"])
def test_rare_right_group(kind):
    x = np.arange(2000)
    d = np.random.default_rng(42).integers(2, size=len(x))
    effect = 2 + 9 * (x >= 1980)
    cs = CrossSection(pd.DataFrame({"x": x, "d": d, "y": d * effect}), "y", "d", ("x",))
    p = uplift.policy(cs, effect, cost=1, budget=10, kind=kind, seed=0)
    for rows in (np.arange(len(x)), p.evaluation_rows):
        mask = p.assign(cs.data.iloc[rows])
        gain = (effect[rows][mask] - 1).sum()
        print(kind, len(rows), gain)
        assert mask.sum() == 10
        assert gain >= 0.95 * 100


@pytest.mark.parametrize("budget", [200, 250])
def test_tree_budget_binds_only_on_larger_batches(budget):
    x = np.tile([0, 1, 0, 1], 50)
    d = np.tile([0, 0, 1, 1], 50)
    cs = CrossSection(pd.DataFrame({"x": x, "d": d, "y": d * (2 + 9 * x)}), "y", "d", ("x",))
    p = uplift.policy(cs, lambda z: 2 + 9 * z[:, 0], cost=1, budget=budget, kind="tree")
    for n in (budget, 20, budget + 17, budget):
        batch = np.repeat([0, 1], n)[:, None]
        mask = p.assign(batch)
        gain = (1 + 9 * batch[mask, 0]).sum()
        print(budget, len(batch), gain)
        assert gain == (11 * n if 2 * n <= budget else 10 * budget)
        expected = np.arange(2 * n) if 2 * n <= budget else np.arange(n, n + budget)
        np.testing.assert_array_equal(np.flatnonzero(mask), expected)


@pytest.mark.parametrize("kind", ["threshold", "tree"])
@pytest.mark.parametrize("center", [997, 999, 1000])
def test_narrow_interior_group(kind, center):
    x = np.arange(2000)
    d = np.random.default_rng(314).integers(2, size=len(x))
    effect = 2 + 9 * (abs(x - center) < 11)
    cs = CrossSection(pd.DataFrame({"x": x, "d": d, "y": d * effect}), "y", "d", ("x",))
    p = uplift.policy(cs, effect, cost=1, budget=10, kind=kind)
    for rows in (p.evaluation_rows, np.arange(len(x))):
        mask = p.assign(cs.data.iloc[rows])
        gain = (effect[rows][mask] - 1).sum()
        print(kind, len(rows), gain)
        assert mask.sum() == 10
        assert gain >= 0.95 * 100
