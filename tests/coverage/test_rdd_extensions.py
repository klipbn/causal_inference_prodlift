import os

import numpy as np
import pandas as pd
import pytest

from prodlift import CrossSection, rdd, sim


@pytest.mark.parametrize("scenario", ["weak", "kink", "window"])
def test_threshold_inference(scenario: str) -> None:
    runs = int(os.getenv("PRODLIFT_RUNS", "300"))
    hits = []
    rejected = []
    unbounded = 0
    for seed in range(runs):
        rng = np.random.default_rng(seed)
        if scenario == "weak":
            cs = sim.threshold(n=2000, fuzzy=0.97, effect=2, seed=seed).data
            result = rdd.fuzzy(cs, h=0.5, b=0.8)
            hits.append(any(a <= 2 <= b for a, b in result.meta["ar"]))
            unbounded += any(np.isinf(b) for _, b in result.meta["ar"])
            continue
        if scenario == "kink":
            cs = sim.threshold(n=2000, effect=0, seed=seed).data
            result = rdd.kink(cs, h=0.6, b=0.9)
        else:
            df = pd.DataFrame({"x": np.arange(30) - 14.5, "y": rng.normal(size=30)})
            result = rdd.local_randomization(
                CrossSection(df, "y", running="x"), window=15, seed=seed
            )
        hits.append(result.absolute.low <= 0 <= result.absolute.high)
        rejected.append(result.p_value < 0.05)
    coverage = np.mean(hits)
    size = np.mean(rejected) if rejected else 1 - coverage
    print(scenario, runs, coverage, size, unbounded)
    lo, hi, cap = (0.935, 0.965, 0.065) if runs >= 2000 else (0.91, 0.985, 0.085)
    assert lo <= coverage <= hi and size <= cap
    if scenario == "weak":
        assert unbounded > 0


def test_strong_fuzzy() -> None:
    runs = int(os.getenv("PRODLIFT_RUNS", "300"))
    rows = []
    for seed in range(runs):
        cs = sim.threshold(n=2000, fuzzy=0.2, effect=0, seed=seed).data
        e = rdd.fuzzy(cs, h=0.5, b=0.8)
        assert e.se is not None
        rows.append(
            (e.absolute.value, e.se, e.absolute.low <= 0 <= e.absolute.high, e.p_value < 0.05)
        )
    bias, se, coverage, size = np.mean(rows, axis=0)
    print(runs, coverage, size, bias / se)
    lo, hi, cap, tol = (0.935, 0.965, 0.065, 0.1) if runs >= 2000 else (0.91, 0.985, 0.085, 0.2)
    assert lo <= coverage <= hi and size <= cap and abs(bias) <= tol * se
