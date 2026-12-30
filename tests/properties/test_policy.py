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
