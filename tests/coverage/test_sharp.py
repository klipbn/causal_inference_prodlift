import os

import numpy as np
import pandas as pd
import pytest

from prodlift import CrossSection, rdd, sim


def test_sharp_null() -> None:
    runs = int(os.getenv("PRODLIFT_RUNS", "300"))
    results = [rdd.sharp(sim.threshold(effect=0, seed=i).data, h=0.45, b=0.75) for i in range(runs)]
    coverage = np.mean([e.absolute.low <= 0 <= e.absolute.high for e in results])
    size = np.mean([e.p_value < 0.05 for e in results])
    bias = abs(np.mean([e.absolute.value for e in results])) / np.mean([e.se for e in results])
    print(runs, coverage, size, bias)
    lo, hi, cap, limit = (0.935, 0.965, 0.065, 0.1) if runs >= 2000 else (0.91, 0.985, 0.085, 0.2)
    assert lo <= coverage <= hi and size <= cap and bias <= limit


@pytest.mark.parametrize("right", [60, 24])
def test_cluster_threshold(right: int) -> None:
    """A rule applied to whole districts leaves one score per cluster."""
    runs = int(os.getenv("PRODLIFT_RUNS", "300"))
    rng = np.random.default_rng(31)
    c = np.repeat(np.arange(120), 15)
    results = []
    for _ in range(runs):
        score = np.r_[-rng.uniform(size=120 - right), rng.uniform(size=right)]
        y = 0.8 * score[c] + 0.6 * rng.normal(size=120)[c] + rng.normal(size=len(c))
        frame = pd.DataFrame({"s": score[c], "y": y, "c": c})
        e = rdd.sharp(CrossSection(frame, "y", running="s", cluster="c"))
        results.append(
            (e.absolute.low <= 0 <= e.absolute.high, e.p_value < 0.05, e.absolute.value, e.se)
        )
    coverage, size, value, se = np.mean(results, axis=0)
    print(right, runs, coverage, size, value / se)
    low, cap, limit = (0.935, 0.065, 0.1) if runs >= 2000 else (0.91, 0.085, 0.2)
    assert coverage >= low and size <= cap and abs(value) <= limit * se
