"""Seasonal null across the full factorial design, balanced within each run block."""

import os
from itertools import product

import numpy as np
import pandas as pd
import pytest
from scipy.signal import lfilter

import prodlift as lift


@pytest.mark.parametrize("treated", [1, 5])
def test_seasonal_placebo(treated: int) -> None:
    runs = int(os.getenv("PRODLIFT_RUNS", "300"))
    rng = np.random.default_rng(481)
    grid = list(product((15, 60), (20, 100), (0.0, 0.7)))
    estimates = []
    hits = rejects = 0
    for seed in range(runs):
        donors, periods, rho = grid[seed % len(grid)]
        i, t = np.indices((treated + donors, periods))
        noise = rng.normal(size=i.shape)
        noise[:, 0] /= np.sqrt(1 - rho**2)
        y = 100 + 5 * np.sin(2 * np.pi * t / 12) + lfilter([1], [1, -rho], noise)
        df = pd.DataFrame(
            {
                "i": i.ravel(),
                "t": t.ravel(),
                "y": y.ravel(),
                "g": np.where(i.ravel() < treated, periods * 3 // 4, 0),
            }
        )
        panel = lift.Panel(df, "i", "t", "y", cohort="g")
        e = lift.synth.sdid(panel, draws=39, seed=seed)
        assert e.meta["min_p_value"] == 1 / (donors + 1 if treated == 1 else 40)
        assert e.p_value is not None
        rejects += e.p_value < 0.05
        hits += e.absolute.low <= 0 <= e.absolute.high
        estimates.append(e.absolute.value)
    bias = abs(np.mean(estimates)) / np.std(estimates, ddof=1)
    print(treated, runs, hits / runs, rejects / runs, bias)
    assert hits / runs >= (0.935 if runs >= 2000 else 0.91)
    assert rejects / runs <= (0.065 if runs >= 2000 else 0.085)
    assert bias <= (0.1 if runs >= 2000 else 0.2)


@pytest.mark.parametrize(
    "name",
    ["augmented", "penalized", "multi_outcome", "staggered", "matrix_completion", "robust", "trop"],
)
def test_refits(name: str) -> None:
    """Exchangeable seasonal null with enough assignments to reject at 5%."""
    runs = int(os.getenv("PRODLIFT_RUNS", "300"))
    rng = np.random.default_rng(1729)
    staged = name == "staggered"
    i, t = np.indices((21 + int(staged), 6))
    g = np.where(i == 0, 4, np.where((i == 1) & staged, 5, 0))
    frame = pd.DataFrame({"i": i.ravel(), "t": t.ravel(), "g": g.ravel()})
    values = []
    for seed in range(runs):
        panels = []
        for _ in range(2 if name == "multi_outcome" else 1):
            noise = rng.normal(size=i.shape)
            rho = 0.7 if seed % 2 else 0.0
            noise[:, 0] /= np.sqrt(1 - rho**2)
            y = 5 * np.sin(t) + lfilter([1], [1, -rho], noise)
            panels.append(lift.Panel(frame.assign(y=y.ravel()), "i", "t", "y", cohort="g"))
        effects = (
            lift.synth.multi_outcome(panels, seed=seed)
            if len(panels) > 1
            else [getattr(lift.synth, name)(panels[0], seed=seed)]
        )
        assert all(
            e.meta["min_p_value"] == 1 / 21
            and e.p_value is not None
            and np.isfinite([e.absolute.low, e.absolute.high]).all()
            for e in effects
        )
        values.append(
            [
                (e.absolute.value, e.absolute.low <= 0 <= e.absolute.high, e.p_value < 0.05)
                for e in effects
            ]
        )
    points, hits, rejects = np.moveaxis(np.asarray(values), 2, 0)
    bias = abs(points.mean(0)) / points.std(0, ddof=1)
    print(name, runs, hits.mean(0), rejects.mean(0), bias)
    assert np.all(hits.mean(0) >= (0.935 if runs >= 2000 else 0.91))
    assert np.all(rejects.mean(0) <= (0.065 if runs >= 2000 else 0.085))
    assert np.all(bias <= (0.1 if runs >= 2000 else 0.2))


def test_many_refitted_targets() -> None:
    """Joint placebos of many treated units among more donors."""
    runs = int(os.getenv("PRODLIFT_RUNS", "300"))
    rng = np.random.default_rng(1730)
    treated, donors = 15, 45
    i, t = np.indices((treated + donors, 8))
    frame = pd.DataFrame({"i": i.ravel(), "t": t.ravel(), "g": np.where(i < treated, 5, 0).ravel()})
    values = []
    for seed in range(runs):
        y = 10 + rng.normal(size=(len(i), 1)) + rng.normal(size=i.shape)
        panel = lift.Panel(frame.assign(y=y.ravel()), "i", "t", "y", cohort="g")
        e = lift.synth.robust(panel, seed=seed)
        values.append((e.absolute.value, e.absolute.low <= 0 <= e.absolute.high))
    points, hits = np.asarray(values).T
    coverage, bias = hits.mean(), abs(points.mean()) / points.std(ddof=1)
    print("robust", treated, donors, runs, coverage, bias)
    assert coverage >= (0.935 if runs >= 2000 else 0.91)
    assert bias <= (0.1 if runs >= 2000 else 0.2)
