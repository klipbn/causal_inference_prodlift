import numpy as np
import pandas as pd

from prodlift import CrossSection, uplift


def test_optimum():
    rng = np.random.default_rng(89)
    x = rng.normal(size=2000)
    d = rng.integers(2, size=len(x))
    cs = CrossSection(
        pd.DataFrame({"x": x, "d": d, "y": x * d + rng.normal(size=len(x))}), "y", "d", ("x",)
    )
    net = 10 * x - 2
    for kind in ("threshold", "tree"):
        p = uplift.policy(cs, x, value=10, cost=2, budget=501, kind=kind)
        for rows in (np.arange(len(x)), p.evaluation_rows):
            mask = p.assign(cs.data.iloc[rows])
            ratio = net[rows][mask].sum() / np.sort(net[rows])[-250:].sum()
            print(kind, len(rows), ratio)
            assert ratio >= 0.95 and mask.sum() <= 250
