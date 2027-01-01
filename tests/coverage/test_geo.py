import os

import numpy as np
import pandas as pd

import prodlift as pl


def test_geo_design() -> None:
    rng = np.random.default_rng(41)
    runs = int(os.getenv("PRODLIFT_RUNS", "300"))
    n = 60
    k = 20
    base = np.linspace(20, 200, n)
    t = 144
    y = base[:, None] + rng.normal(0, 10, (n, t))
    p = pl.Panel(
        pd.DataFrame(
            {"i": np.repeat(np.arange(n), t), "t": np.tile(np.arange(t), n), "y": y.ravel(), "d": 0}
        ),
        "i",
        "t",
        "y",
        treated="d",
    )
    opts = {"inference": "jackknife", "unit_weights": False, "time_weights": False}
    plan = pl.geo.design(p, k, [3, 6], candidates=24, params=opts, seed=7)
    assert set(plan.test).isdisjoint(plan.control) and len(plan.control) == 40
    assert plan.mde and plan.size is not None

    # Independent Gaussian cells: variance of the difference of arm changes.
    def mde(ids: tuple[int, ...], h: int) -> float:
        return float(
            2.802 * 10 * np.sqrt((1 / k + 1 / (n - k)) * (1 / h + 1 / 66)) / base[list(ids)].mean()
        )

    random = [
        mde(tuple(rng.choice(n, k, replace=False)), int(rng.choice([3, 6]))) for _ in range(runs)
    ]
    truth = mde(plan.test, plan.horizon)
    print("held out", plan.mde, plan.size, "true", truth, "q25", np.quantile(random, 0.25))
    assert truth <= np.quantile(random, 0.25)
    assert plan.size <= 0.07
    h = plan.horizon
    d = np.isin(np.arange(n), plan.test)[:, None] & (np.arange(66 + h) >= 66)
    rows = []
    for _ in range(runs):
        y = base[:, None] + rng.normal(0, 10, d.shape)
        f = pd.DataFrame(
            {
                "i": np.repeat(np.arange(n), 66 + h),
                "t": np.tile(np.arange(66 + h), n),
                "y": y.ravel(),
                "d": d.ravel().astype(int),
            }
        )
        e = pl.geo.lift(pl.Panel(f, "i", "t", "y", treated="d"), k * h, params=opts)
        rows.append((e.p_value < 0.05, e.absolute.value, e.se))
    size, bias, se = np.mean(rows, axis=0)
    print("size bias/se", size, bias / se)
    assert size <= (0.065 if runs >= 2000 else 0.07)
    assert abs(bias / se) <= (0.1 if runs >= 2000 else 0.2)


def test_geo_lift() -> None:
    runs = int(os.getenv("PRODLIFT_RUNS", "300"))
    rng = np.random.default_rng(13)
    rows = []
    d = (np.arange(60)[:, None] < 25) & (np.arange(10) >= 6)
    for _ in range(runs):
        y = 100 + rng.normal(0, 5, d.shape) + d * 4
        spend = 200 + rng.normal(0, 10)
        f = pd.DataFrame(
            {
                "i": np.repeat(np.arange(60), 10),
                "t": np.tile(np.arange(10), 60),
                "y": y.ravel(),
                "d": d.ravel().astype(int),
            }
        )
        e = pl.geo.lift(
            pl.Panel(f, "i", "t", "y", treated="d"),
            (spend, 10, 0),
            params={"inference": "jackknife", "unit_weights": False, "time_weights": False},
        )
        rows.append(
            (
                e.iroas.low <= 2 <= e.iroas.high,
                e.iroas.value - 2,
                (e.iroas.high - e.iroas.low) / 3.92,
            )
        )
    cov, bias, se = np.mean(rows, axis=0)
    print("iROAS coverage bias/se", cov, bias / se)
    lo, hi, b = (0.935, 0.965, 0.1) if runs >= 2000 else (0.91, 0.985, 0.2)
    assert lo <= cov <= hi and abs(bias / se) <= b
