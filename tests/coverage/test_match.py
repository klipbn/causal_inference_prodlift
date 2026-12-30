"""Three-dimensional selection with a known zero effect."""

import os

import numpy as np
import pandas as pd

import prodlift as lift
from prodlift.obs import match


def scenario(n: int, seed: int) -> lift.CrossSection:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(size=(n, 3)), columns=list("abc"))
    score = df.to_numpy().sum(axis=1)
    df["d"] = rng.binomial(1, 1 / (1 + np.exp(-0.55 * score)))
    df["y"] = 2 * score + rng.normal(size=n)
    return lift.CrossSection(df, "y", "d", tuple("abc"))


def test_three_features() -> None:
    runs = int(os.environ.get("PRODLIFT_RUNS", "300"))
    results = []
    for seed in range(runs):
        cs = scenario(1200, seed)
        e = match(cs, estimand="ATT")
        raw = match(cs, estimand="ATT", bias_adjust=False)
        results.append((e.absolute.value, e.se, e.p_value < 0.05, raw.absolute.value))
    bias, se, size, raw_bias = np.mean(results, axis=0)
    print(f"{runs=} {bias=} {se=} {size=} coverage={1 - size} {raw_bias=}")
    quick = runs < 2000
    low, high = (0.91, 0.985) if quick else (0.935, 0.965)
    assert low <= 1 - size <= high
    assert size <= (0.085 if quick else 0.065)
    assert abs(bias) <= (0.2 if quick else 0.1) * se
    assert raw_bias > se
