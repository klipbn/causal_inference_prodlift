import os

import numpy as np
import pandas as pd
import pytest

import prodlift as lift


@pytest.mark.parametrize("method", ["dr", "ipw", "reg", "triple"])
def test_pair_coverage(method: str) -> None:
    runs = int(os.environ.get("PRODLIFT_RUNS", "300"))
    errors = []
    for seed in range(runs):
        rng = np.random.default_rng(seed)
        i = np.arange(800)
        x = rng.normal(size=len(i))
        g, a = rng.random((2, len(i))) < 1 / (1 + np.exp(-0.45 * x))
        pre = rng.normal(size=len(i))
        trend = x + (g * x + a if method == "triple" else 0)
        d = pd.DataFrame({"i": i, "t": 1, "y": pre, "x": x, "g": g * 2, "a": a})
        post = d.assign(t=2, y=pre + trend + rng.normal(size=len(i)))
        p = lift.Panel(
            pd.concat([d, post], ignore_index=True), "i", "t", "y", cohort="g", covariates=("x",)
        )
        e = (
            lift.did.triple(p, eligible="a")
            if method == "triple"
            else lift.did.two_by_two(p, method=method)
        )
        assert e.se is not None and e.se > 0
        errors.append((e.absolute.low <= 0 <= e.absolute.high, e.absolute.value, e.se))
    coverage, bias, se = np.mean(errors, axis=0)
    print(method, coverage, 1 - coverage, bias / se)
    lo, hi, size, limit = (0.91, 0.985, 0.085, 0.2) if runs < 2000 else (0.935, 0.965, 0.065, 0.1)
    assert lo <= coverage <= hi and 1 - coverage <= size + 1e-15 and abs(bias) <= limit * se


@pytest.mark.parametrize("varying", [False, True])
def test_weighted_triple_in_small_cells(varying: bool) -> None:
    runs = int(os.environ.get("PRODLIFT_RUNS", "300"))
    size = 10
    g, a = np.repeat([1, 1, 0, 0], size), np.tile(np.repeat([1, 0], size), 2)
    i = np.arange(4 * size)
    covered = []
    for seed in range(runs):
        rng = np.random.default_rng([17, seed])
        w = np.exp(0.5 * rng.normal(size=len(i))) if varying else np.full(len(i), 3.0)
        d = pd.DataFrame({"i": i, "t": 1, "y": 0.0, "g": g * 2, "a": a, "w": w})
        d = pd.concat([d, d.assign(t=2, y=rng.normal(size=len(i)))], ignore_index=True)
        e = lift.did.triple(lift.Panel(d, "i", "t", "y", cohort="g", weight="w"), eligible="a")
        covered.append(e.absolute.low <= 0 <= e.absolute.high)
    coverage = float(np.mean(covered))
    print("triple", "varying" if varying else "constant", coverage)
    lo, hi = (0.91, 0.985) if runs < 2000 else (0.93, 0.965)
    assert lo <= coverage <= hi
