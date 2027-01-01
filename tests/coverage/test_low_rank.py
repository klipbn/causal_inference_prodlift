import os

import numpy as np
import pandas as pd
import pytest

import prodlift as lift


@pytest.mark.parametrize("name", ["matrix_completion", "robust", "factor", "trop"])
def test_low_rank(name: str) -> None:
    runs = int(os.getenv("PRODLIFT_RUNS", "300"))
    rng = np.random.default_rng(503)
    i, t = np.indices((12, 18))
    df = pd.DataFrame({"i": i.flatten(), "t": t.flatten(), "g": np.where(i.flatten() == 0, 16, 0)})
    errors = []
    hits = 0
    for seed in range(runs):
        f = rng.normal(size=(2, 18))
        y = rng.normal(size=(12, 2)) @ f + rng.normal(scale=0.2, size=t.shape)
        y[0, 16:] += 1
        df["y"] = y.ravel()
        p = lift.Panel(df, "i", "t", "y", cohort="g")
        r = getattr(lift.synth, name)(p, seed=seed)
        errors.append(r.absolute.value - 1)
        if name == "factor":
            hits += r.absolute.low <= 1 <= r.absolute.high
    bias = abs(np.mean(errors)) / np.std(errors, ddof=1)
    print(name, runs, bias, hits / runs if name == "factor" else None)
    assert bias <= (0.2 if runs < 2000 else 0.1)
    assert np.mean(np.square(errors)) < 2
    if name == "factor":
        assert 0.91 <= hits / runs <= 0.985 if runs < 2000 else 0.935 <= hits / runs <= 0.965


def test_many_factor_targets() -> None:
    """A weak shock shared by all units does not average out over many targets."""
    runs = int(os.getenv("PRODLIFT_RUNS", "300"))
    rng = np.random.default_rng(504)
    i, t = np.indices((50, 12))
    df = pd.DataFrame({"i": i.ravel(), "t": t.ravel(), "g": np.where(i < 20, 8, 0).ravel()})
    values = []
    for seed in range(runs):
        shock = 0.3 * rng.normal(size=12).cumsum()
        y = rng.normal(size=(50, 1)) + shock + rng.normal(size=i.shape)
        p = lift.Panel(df.assign(y=y.ravel()), "i", "t", "y", cohort="g")
        r = lift.synth.factor(p, seed=seed)
        values.append((r.absolute.value, r.absolute.low <= 0 <= r.absolute.high))
    points, hits = np.asarray(values).T
    bias = abs(points.mean()) / points.std(ddof=1)
    print("factor", runs, hits.mean(), bias)
    assert hits.mean() >= (0.935 if runs >= 2000 else 0.91)
    assert bias <= (0.1 if runs >= 2000 else 0.2)
