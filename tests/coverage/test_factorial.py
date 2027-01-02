import os

import numpy as np
import pandas as pd
import pytest

import prodlift as lift


@pytest.mark.parametrize("name", ["cluster", "cace", "interaction"])
def test_randomized(name):
    runs = int(os.environ.get("PRODLIFT_RUNS", "300"))
    rng = np.random.default_rng(640)
    c = np.repeat(np.arange(100), 10)
    results = []
    for _ in range(runs):
        z = c % 2 if name == "cluster" else rng.integers(2, size=len(c))
        b = rng.integers(2, size=len(c))
        y = rng.normal(size=len(c))
        if name == "cluster":
            y += rng.normal(size=100)[c]
        d = z * (y > 0)
        df = pd.DataFrame({"z": z, "b": b, "y": y, "d": d, "c": c})
        t = lift.Trial(
            df,
            "z",
            0,
            (lift.Mean("m", "y"),),
            cluster="c" if name == "cluster" else None,
            exposed="d",
        )
        kwargs = {"other": "b"} if name == "interaction" else {}
        e = getattr(lift.experiment, name)(t, metric="m", **kwargs)
        results.append(
            (e.absolute.value, e.se, e.absolute.low <= 0 <= e.absolute.high, e.p_value < 0.05)
        )
    bias, se, cover, size = np.mean(results, axis=0)
    print(name, runs, cover, size, bias / se)
    lo, hi, limit, tol = (0.935, 0.965, 0.065, 0.1) if runs >= 2000 else (0.91, 0.985, 0.085, 0.2)
    assert lo <= cover <= hi and size <= limit and abs(bias) <= tol * se


def test_cluster_ratio():
    runs = int(os.environ.get("PRODLIFT_RUNS", "300"))
    rng = np.random.default_rng(641)
    c = np.repeat(np.arange(100), 10)
    results = []
    for _ in range(runs):
        d = rng.integers(1, 10, len(c))
        y = 2 * d + rng.normal(size=100)[c] + rng.normal(size=len(c))
        df = pd.DataFrame({"c": c, "z": c % 2, "y": y, "d": d})
        t = lift.Trial(df, "z", 0, (lift.Ratio("m", "y", "d"),), cluster="c")
        e = lift.experiment.ratio(t, metric="m")
        assert e.method == "experiment.cluster" and e.inference == "cluster_delta"
        results.append(
            (e.absolute.value, e.se, e.absolute.low <= 0 <= e.absolute.high, e.p_value < 0.05)
        )
    bias, se, cover, size = np.mean(results, axis=0)
    print("cluster_ratio", runs, cover, size, bias / se)
    lo, hi, limit, tol = (0.935, 0.965, 0.065, 0.1) if runs >= 2000 else (0.91, 0.985, 0.085, 0.2)
    assert lo <= cover <= hi and size <= limit and abs(bias) <= tol * se


@pytest.mark.parametrize("kind", ["mean", "ratio"])
def test_small_arm(kind):
    """One cluster in ten is treated and cluster sizes vary."""
    # It covers 94.5% on 40,000 other draws. With 300, chance alone can break the limits.
    runs = max(2000, int(os.environ.get("PRODLIFT_RUNS", "300")))
    rng = np.random.default_rng(642)
    results = []
    for _ in range(runs):
        c = np.repeat(np.arange(100), 1 + rng.poisson(5, 100))
        d = rng.integers(1, 10, len(c)) if kind == "ratio" else np.ones(len(c))
        y = 2 * d + rng.normal(size=100)[c] + rng.normal(size=len(c))
        df = pd.DataFrame({"c": c, "z": (c < 10).astype(int), "y": y, "d": d})
        m = lift.Ratio("m", "y", "d") if kind == "ratio" else lift.Mean("m", "y")
        t = lift.Trial(df, "z", 0, (m,), cluster="c", expected_split={0: 0.9, 1: 0.1})
        e = lift.experiment.cluster(t, metric="m")
        assert e.inference == "cluster_welch"
        results.append(
            (e.absolute.value, e.se, e.absolute.low <= 0 <= e.absolute.high, e.p_value < 0.05)
        )
    bias, se, cover, size = np.mean(results, axis=0)
    print("small_arm", kind, runs, cover, size, bias / se)
    assert 0.935 <= cover <= 0.965 and size <= 0.065 and abs(bias) <= 0.1 * se
