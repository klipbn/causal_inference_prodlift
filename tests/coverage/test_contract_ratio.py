"""Check aggregation identity over random panels, without statistical inference."""

import os

import numpy as np
import pandas as pd

from prodlift import Panel


def test_denominator_weighted_ratio() -> None:
    rng = np.random.default_rng(13)
    for _ in range(int(os.environ.get("PRODLIFT_RUNS", "300"))):
        n = rng.integers(1, 1000, size=40)
        y = rng.binomial(n, 0.2)
        df = pd.DataFrame({"i": np.arange(40) // 4, "t": np.arange(40) % 4, "y": y, "n": n, "g": 2})
        a = Panel(df, "i", "t", "y", cohort="g", denominator="n").arrays()
        np.testing.assert_allclose(
            np.average(a.Y, weights=a.weights), y.sum() / n.sum(), rtol=1e-14
        )
