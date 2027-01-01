import os

import numpy as np
import pandas as pd
import pytest

from prodlift import CrossSection, uplift


@pytest.mark.parametrize("kind", ["threshold", "tree"])
def test_policy_value(kind):
    runs = int(os.getenv("PRODLIFT_RUNS", "300"))
    rng = np.random.default_rng(752)
    results = []
    for i in range(runs):
        x = rng.uniform(-1, 1, 800)
        if kind == "tree":
            x = np.sign(x) * 0.5
        d = rng.integers(2, size=len(x))
        y = d * (1 + x) + rng.normal(size=len(x))
        cs = CrossSection(pd.DataFrame({"x": x, "d": d, "y": y}), "y", "d", ("x",))
        p = uplift.policy(cs, 1 + x, cost=1, seed=i, kind=kind)
        # Integral of positive or negated negative part of either distribution.
        results.append(
            [
                (v.low <= 0.25 <= v.high, v.value - 0.25, (v.high - v.low) / 3.92)
                for v in p.value.values()
            ]
        )
    for cov, bias, se in np.mean(results, axis=0):
        print(kind, runs, cov, bias / se)
        lo, hi, bound = (0.935, 0.965, 0.1) if runs >= 2000 else (0.91, 0.985, 0.2)
        assert lo <= cov <= hi and abs(bias / se) <= bound
