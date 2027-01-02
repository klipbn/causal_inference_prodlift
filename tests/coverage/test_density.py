import os

import numpy as np
import pandas as pd
import pytest

from prodlift import CrossSection
from prodlift.rdd import density, placebo_cutoffs


def test_density_size_power() -> None:
    runs = int(os.getenv("PRODLIFT_RUNS", "300"))
    rng = np.random.default_rng(93)
    counts = np.zeros(2)
    for _ in range(runs):
        x = rng.normal(size=5000)
        for i in range(2):
            if i:
                moved = np.flatnonzero(x < 0)
                x[moved[np.argsort(x[moved])[-250:]]] *= -1
            cs = CrossSection(pd.DataFrame({"x": x, "y": 0.0}), "y", running="x")
            counts[i] += density(cs).status == "fail"
    size, power = counts / runs
    print(runs, size, power)
    assert size <= (0.065 if runs >= 2000 else 0.07)
    assert power > 0.8


def test_density_promised_power() -> None:
    """A quarter of the rows below the cutoff move above it, so the jump is half the density."""
    runs = int(os.getenv("PRODLIFT_RUNS", "300"))
    rng = np.random.default_rng(931)
    for rows in (300, 800):
        found, promised = [], []
        for _ in range(runs):
            x = rng.uniform(-1, 1, rows)
            # The moved band is wider than the automatic bandwidth.
            x[(x < 0) & (x > -0.5) & (rng.random(rows) < 0.25)] *= -1
            check = density(CrossSection(pd.DataFrame({"x": x, "y": 0.0}), "y", running="x"))
            found.append(check.status == "fail")
            promised.append(check.params["power"])
        print("promised", runs, rows, np.mean(found), np.mean(promised))
        assert np.mean(found) == pytest.approx(np.mean(promised), abs=0.08)


def test_placebo_size_power() -> None:
    runs = int(os.getenv("PRODLIFT_RUNS", "300"))
    rng = np.random.default_rng(930)
    counts = np.zeros(2)
    for _ in range(runs):
        x = rng.uniform(-2, 2, 1000)
        y = rng.normal(size=len(x)) + 5 * (x >= 0)
        z = rng.normal(size=len(x))
        for i in range(2):
            data = pd.DataFrame({"x": x, "y": y, "z": z + 3 * i * (x >= 0)})
            cs = CrossSection(data, "y", running="x", covariates=("z",))
            counts[i] += placebo_cutoffs(cs).status == "fail"
    size, power = counts / runs
    print("placebo", runs, size, power)
    assert size <= (0.065 if runs >= 2000 else 0.085)
    assert power > 0.8
