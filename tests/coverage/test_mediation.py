import os

import numpy as np
import pandas as pd

from prodlift import CrossSection, mediation


def test_interaction():
    runs = int(os.getenv("PRODLIFT_RUNS", "300"))
    rng = np.random.default_rng(1104)
    results = []
    for seed in range(runs):
        x, u, v = rng.normal(size=(3, 1200))
        d = rng.binomial(1, 0.4 + 0.2 * (x > 0))
        m = 0.5 * x + 0.5 * d + u
        y = x + m + d * m + v
        cs = CrossSection(
            pd.DataFrame({"x": x, "d": d, "y": y, "m": m}), "y", "d", ("x",), mediator="m"
        )
        effects = mediation.natural(cs, folds=2, repeats=1, seed=seed, draws=499)
        results.append(
            [
                (e.absolute.value - t, e.se, e.absolute.low <= t <= e.absolute.high)
                for e, t in zip(effects, [0, 1, 1], strict=True)
            ]
        )
    bias, se, cov = np.mean(results, axis=0).T
    print("coverage", cov, "size", 1 - cov[0], "bias/SE", bias / se)
    lo, hi, b = (0.935, 0.965, 0.1) if runs >= 2000 else (0.91, 0.985, 0.2)
    assert np.all((lo <= cov) & (cov <= hi))
    assert cov[0] >= (0.935 if runs >= 2000 else 0.915)
    assert np.all(abs(bias / se) <= b)
