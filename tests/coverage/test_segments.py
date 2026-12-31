import os

import numpy as np
import pandas as pd

from prodlift import CrossSection
from prodlift.uplift import gates, segments

RUNS = int(os.environ.get("PRODLIFT_RUNS", "300"))


def test_homogeneous() -> None:
    rng = np.random.default_rng(7103)
    special = gate = family = covered = 0
    raw = shrunk = 0.0
    for i in range(RUNS):
        x = np.repeat(np.arange(20), 200)
        d = rng.binomial(1, 0.5, len(x))
        y = rng.normal(size=len(x)) + d
        cs = CrossSection(pd.DataFrame({"x": x, "d": d, "y": y}), "y", "d", ("x",))
        result = gates(cs, x, seed=i)
        gate += result[0].meta["heterogeneity_p"] < 0.05
        covered += result[0].absolute.low <= 1 <= result[0].absolute.high
        table = segments(cs, "x")
        assert len(table) == 20
        special += any(e.meta["special"] for e in table)
        family += any(e.meta["adjusted_p"] < 0.05 for e in table)
        raw += sum((e.meta["raw"] - 1) ** 2 for e in table)
        shrunk += sum((e.absolute.value - 1) ** 2 for e in table)
    print(
        RUNS,
        "GATES size, coverage, segment FWER before and after Q, raw and shrunk MSE",
        gate / RUNS,
        covered / RUNS,
        family / RUNS,
        special / RUNS,
        raw / (20 * RUNS),
        shrunk / (20 * RUNS),
    )
    assert gate / RUNS <= 0.065
    assert covered / RUNS >= (0.935 if RUNS >= 2000 else 0.91)
    assert special <= family
    assert family / RUNS <= (0.065 if RUNS >= 2000 else 0.085)
    assert shrunk < raw


def test_rare_binary() -> None:
    rng = np.random.default_rng(7103)
    x = np.repeat(np.arange(20), 200)
    d = np.tile([0, 1], 2000)
    family = special = gate = 0
    raw = shrunk = 0.0
    for i in range(RUNS):
        y = rng.binomial(1, 0.005 + 0.03 * d)
        cs = CrossSection(pd.DataFrame({"x": x, "d": d, "y": y}), "y", "d", ("x",))
        table = segments(cs, "x")
        family += any(e.meta["adjusted_p"] < 0.05 for e in table)
        special += any(e.meta["special"] for e in table)
        gate += gates(cs, x, seed=i)[0].meta["heterogeneity_p"] < 0.05
        raw += sum((e.meta["raw"] - 0.03) ** 2 for e in table)
        shrunk += sum((e.absolute.value - 0.03) ** 2 for e in table)
    print(
        RUNS,
        "binary GATES size, FWER before and after Q, raw and shrunk MSE",
        gate / RUNS,
        family / RUNS,
        special / RUNS,
        raw / (20 * RUNS),
        shrunk / (20 * RUNS),
    )
    assert special <= family
    assert family / RUNS <= (0.065 if RUNS >= 2000 else 0.085)
    assert gate / RUNS <= 0.065
    assert shrunk < raw


def test_small_groups() -> None:
    gate = family = special = 0
    raw = shrunk = 0.0
    for k in (5, 20):
        rng = np.random.default_rng(42)
        x = np.repeat(np.arange(k), 10)
        d = np.tile([0, 1], 5 * k)
        for i in range(RUNS):
            y = rng.normal(size=len(x)) + d
            cs = CrossSection(pd.DataFrame({"x": x, "d": d, "y": y}), "y", "d", ("x",))
            if k == 5:
                gate += gates(cs, x, seed=i)[0].meta["heterogeneity_p"] < 0.05
            else:
                table = segments(cs, "x")
                family += any(e.meta["adjusted_p"] < 0.05 for e in table)
                special += any(e.meta["special"] for e in table)
                raw += sum((e.meta["raw"] - 1) ** 2 for e in table)
                shrunk += sum((e.absolute.value - 1) ** 2 for e in table)
    print(
        RUNS,
        "small GATES, family, special, MSE",
        gate,
        family,
        special,
        raw / (20 * RUNS),
        shrunk / (20 * RUNS),
    )
    assert gate / RUNS <= 0.065
    assert special <= family
    assert family / RUNS <= (0.065 if RUNS >= 2000 else 0.085)
    assert shrunk < raw


def test_segment_intervals() -> None:
    """Marginal coverage over exchangeable effects, before and after pooling."""
    rng = np.random.default_rng(1402)
    g = np.repeat(np.arange(20), 100)
    d = np.arange(len(g)) % 2
    results = []
    for _ in range(RUNS):
        truth = rng.normal(size=20)
        y = d * truth[g] + rng.normal(size=len(g))
        cs = CrossSection(pd.DataFrame({"x": g, "d": d, "y": y}), "y", "d", ("x",))
        for shrink in (False, True):
            table = segments(cs, "x", shrink=shrink)
            results.append(
                [
                    (e.absolute.value - t, e.se, e.absolute.low <= t <= e.absolute.high)
                    for e, t in zip(table, truth, strict=True)
                ]
            )
    bias, se, coverage = np.mean(np.reshape(results, (RUNS, 2, 20, 3)), axis=(0, 2)).T
    print(RUNS, "Welch and pooled", coverage, 1 - coverage, bias / se)
    low, high, tol = (0.935, 0.965, 0.1) if RUNS >= 2000 else (0.91, 0.985, 0.2)
    assert np.all((low <= coverage) & (coverage <= high))
    assert np.all(abs(bias) <= tol * se)
