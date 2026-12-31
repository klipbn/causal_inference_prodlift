"""Null inference with finite-variance tails, rare counts and dependent observations."""

import os

import numpy as np
import pandas as pd
import pytest

import prodlift as lift


@pytest.mark.parametrize(
    "case", ["t3", "allocation_1_to_19", "binary_p005", "ar095", "four_clusters"]
)
def test_stress(case: str) -> None:
    runs = int(os.getenv("PRODLIFT_RUNS", "300"))
    rng = np.random.default_rng(1401)
    results = []
    for _ in range(runs):
        clusters = case in {"four_clusters", "ar095"}
        if clusters:
            groups = 4 if case == "four_clusters" else 100
            c = np.repeat(np.arange(groups), 12)
            z = c % 2
            noise = rng.normal(size=(groups, 12))
            for j in range(1, 12):
                noise[:, j] = 0.95 * noise[:, j - 1] + np.sqrt(1 - 0.95**2) * noise[:, j]
            y = noise.ravel()
        else:
            n = 10000 if case == "binary_p005" else 2000
            c = np.arange(n)
            z = (c < (100 if case == "allocation_1_to_19" else n // 2)).astype(int)
            if case == "binary_p005":
                y = rng.binomial(1, 0.005, n)
            else:
                y = rng.standard_t(3, n) if case == "t3" else rng.normal(size=n)
        trial = lift.Trial(
            pd.DataFrame({"z": z, "y": y, "c": c}),
            "z",
            0,
            (lift.Mean("y", "y"),),
            cluster="c" if clusters else None,
        )
        e = (lift.experiment.cluster if clusters else lift.experiment.mean)(trial, metric="y")
        results.append(
            (
                e.absolute.value,
                e.se,
                e.absolute.low <= 0 <= e.absolute.high,
                e.p_value < 0.05,
                np.isinf(e.absolute.high),
            )
        )
    bias, se, coverage, size, unbounded = np.mean(results, axis=0)
    print(case, runs, len(y), coverage, size, bias / se, unbounded)
    lo, hi, cap, tol = (0.935, 0.965, 0.065, 0.1) if runs >= 2000 else (0.91, 0.985, 0.085, 0.2)
    assert size <= cap and abs(bias) <= tol * se and coverage >= lo
    if case == "four_clusters":
        # Six equiprobable assignments cannot resolve a two-sided 5% test.
        assert unbounded == 1 and size == 0 and coverage == 1
    else:
        assert coverage <= hi and unbounded == 0


def test_wild_unequal() -> None:
    """Eight independent clusters with unequal sizes and common within-cluster shocks."""
    runs = int(os.getenv("PRODLIFT_RUNS", "300"))
    rng = np.random.default_rng(1403)
    c = np.repeat(np.arange(8), [20, 40, 80, 160] * 2)
    values = []
    control = []
    warnings = 0
    for seed in range(runs):
        y = rng.normal(size=8)[c] + rng.normal(size=len(c))
        trial = lift.Trial(
            pd.DataFrame({"c": c, "z": c // 4, "y": y}), "z", 0, (lift.Mean("y", "y"),), cluster="c"
        )
        e = lift.experiment.cluster(trial, metric="y", seed=seed, draws=399)
        control.append((e.meta["wild_low"] <= 0 <= e.meta["wild_high"], e.meta["wild_p"] <= 0.05))
        warnings += any(c.id == "experiment.wild_unequal" and c.status == "warn" for c in e.checks)
        values.append(
            (e.absolute.value, e.se, e.absolute.low <= 0 <= e.absolute.high, e.p_value <= 0.05)
        )
    bias, se, coverage, size = np.mean(values, axis=0)
    old_cov, old_size = np.mean(control, axis=0)
    print("wild only", runs, old_cov, old_size, bias / se)
    print("wild + exact", runs, coverage, size, bias / se, warnings)
    lo, _, cap, tol = (0.935, 0.965, 0.065, 0.1) if runs >= 2000 else (0.91, 0.985, 0.085, 0.2)
    assert old_cov < lo and old_size > cap
    assert coverage >= lo and size <= cap and abs(bias) <= tol * se
    assert warnings == runs
