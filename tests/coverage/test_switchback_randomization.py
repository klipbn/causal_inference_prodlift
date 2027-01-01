import os

import numpy as np
import pandas as pd
import pytest

from prodlift import Panel, switchback


@pytest.mark.parametrize("assignment", ["random", "balanced"])
def test_switchback_randomization(assignment):
    runs = int(os.getenv("PRODLIFT_RUNS", "300"))
    rng = np.random.default_rng(313)
    rejects = np.zeros(4)
    for seed in range(runs):
        plan = switchback.design(60, 6, 1, n_blocks=12, assignment=assignment, seed=seed)
        d = plan.schedule.astype(float)
        noise = rng.normal(size=d.shape)
        lag = np.pad(d, ((0, 0), (2, 0)))
        regular = noise + d + lag[:, 1:-1]
        df = pd.DataFrame(
            {"i": np.repeat(range(6), 60), "t": np.tile(range(60), 6), "d": d.ravel()}
        )
        for j, (null, y) in enumerate(
            [
                ("effect", noise),
                ("carryover", regular),
                ("anticipation", regular + lag[:, :-2]),
                ("carryover", regular + lag[:, :-2]),
            ]
        ):
            baseline = pd.DataFrame({"i": range(6), "t": -1, "d": 0.0, "y": 0.0})
            panel = Panel(
                pd.concat([baseline, df.assign(y=y.ravel())], ignore_index=True),
                "i",
                "t",
                "y",
                treated="d",
            )
            check = switchback.randomization_test(
                panel, plan, 1, draws=399, null=null, seed=seed + 10000
            )
            rejects[j] += check.statistic <= 0.05
    rates = rejects / runs
    print(assignment, runs, rates)
    assert max(rates[:3]) <= 0.065 and rates[3] > 0.5


@pytest.fixture(scope="module", params=["random", "balanced"])
def single_market_rates(request):
    assignment = request.param
    runs = int(os.getenv("PRODLIFT_RUNS", "300"))
    rng = np.random.default_rng(313)
    rejects = np.zeros(2)
    for seed in range(runs):
        plan = switchback.design(60, 1, 1, n_blocks=12, assignment=assignment, seed=seed)
        d = plan.schedule[0].astype(float)
        lag = np.pad(d, (2, 0))
        regular = rng.normal(size=60) + d + lag[1:-1]
        for j, y in enumerate((regular, regular + lag[:-2])):
            df = pd.DataFrame({"i": 0, "t": range(-1, 60), "d": np.r_[0, d], "y": np.r_[0, y]})
            panel = Panel(df, "i", "t", "y", treated="d")
            check = switchback.randomization_test(
                panel, plan, 1, null="carryover", seed=seed + 10000
            )
            rejects[j] += check.statistic <= 0.05
    rates = rejects / runs
    print(assignment, "single", runs, rates)
    return rates


def test_single_market_size(single_market_rates):
    assert single_market_rates[0] <= 0.065
    assert single_market_power_bound() < 0.5


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="T7.3: one market with 12 blocks cannot meet the 50% carryover power target",
)
def test_single_market_power(single_market_rates):
    power = single_market_rates[1]
    print(power)
    assert single_market_rates[1] > 0.5, f"Level-5% power ceiling {single_market_power_bound():.4f}"


def single_market_power_bound():
    """Upper bound for any level-.05 test under unrestricted time effects.

    A valid null matches the alternative except at the second period of
    each new block, where an independent fair coin replaces the old label.
    At those 11 periods the alternative log likelihood ratio increments
    are iid log(2 sigmoid(X)), X ~ N(.5,1), even conditional on schedule.
    For any rejection rule R, P1(R) <= 4 P0(R) + E1[(1-4/L)_+].
    Round log increments upwards, including the entire lower tail.
    """
    from scipy.signal import fftconvolve
    from scipy.special import ndtr

    grid = np.arange(-8000, 695) / 1000
    odds = np.exp(grid[:-1]) / (2 - np.exp(grid[:-1]))
    mass = np.diff(np.r_[0, ndtr(np.log(odds) - 0.5), 1])
    total = mass
    for _ in range(10):
        total = fftconvolve(total, mass)
    log_ratio = 11 * grid[0] + np.arange(total.size) / 1000
    return 4 * 0.05 + total @ np.maximum(0, 1 - 4 * np.exp(-log_ratio))


def test_gaussian_power_ceiling() -> None:
    """Independent exact bound for a valid Gaussian mixture of sharp nulls."""
    from scipy.stats import ncx2

    plan = switchback.design(60, 1, 1, n_blocks=12)
    blocks = np.searchsorted(plan.starts, np.arange(60), side="right") - 1
    # Only the second observation after a boundary loses the lag-two label.
    hidden = (blocks[:-2] != blocks[1:-1]) & (blocks[:-2] != blocks[2:])
    n = int(hidden.sum())
    assert n == 11
    cutoff = ncx2.ppf(0.05, n, 5 * n)
    assert gaussian_power_ceiling(n) == pytest.approx(0.462163447254322)
    assert gaussian_power_ceiling(n) < 0.5
    assert gaussian_power_ceiling(6 * n) > 0.5
    assert ncx2.cdf(cutoff, n, 5 * n) == pytest.approx(0.05)


def gaussian_power_ceiling(n: int) -> float:
    """Neyman-Pearson power against the null in docs/evidence/switchback-power.md."""
    from scipy.stats import ncx2

    variance = 1.25
    center = 0.5 * variance / (variance - 1)
    radius_sq = variance * ncx2.ppf(0.05, n, n * center**2 / variance)
    return float(ncx2.cdf(radius_sq, n, n * (center - 0.5) ** 2))
