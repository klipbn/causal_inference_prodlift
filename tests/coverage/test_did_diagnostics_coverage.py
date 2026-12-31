import os

import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2

import prodlift as lift
from prodlift.core.effect import Effect, Interval

RUNS = int(os.environ.get("PRODLIFT_RUNS", "300"))


def test_pretrend_power() -> None:
    cov = np.array([[1, 0.4, 0], [0.4, 2, 0], [0, 0, 1]])
    e = Effect(
        "did.att_gt",
        "y",
        "ATT",
        Interval(1, 0, 2),
        meta={"base": "universal"},
        tables={
            "event": pd.DataFrame({"event": [-3, -2, 0], "att": [0, 0, 1]}),
            "event_cov": pd.DataFrame(cov),
        },
    )
    slope = lift.did.pretrend_power(e).params["slope"]
    x = np.random.default_rng(42).multivariate_normal(
        np.array([-2, -1]) * slope, cov[:2, :2], size=RUNS * 20
    )
    rate = np.mean(((x @ np.linalg.inv(cov[:2, :2])) * x).sum(axis=1) > chi2.ppf(0.95, 2))
    print(len(x), rate)
    assert 0.47 <= rate <= 0.53


def test_bacon() -> None:
    rng = np.random.default_rng(17)
    worst = 0.0
    for _ in range(RUNS):
        g = rng.integers(2, 7, 12)
        g[:2] = [2, 4]
        y = rng.normal(size=(12, 6))
        d = (np.arange(1, 7) >= g[:, None]).astype(float)
        z = d - d.mean(0) - d.mean(1)[:, None] + d.mean()
        frame = pd.DataFrame(
            {
                "i": np.repeat(np.arange(12), 6),
                "t": np.tile(np.arange(1, 7), 12),
                "g": g.repeat(6),
                "y": y.ravel(),
            }
        )
        b = lift.did.bacon(lift.Panel(frame, "i", "t", "y", cohort="g"))
        worst = max(worst, abs(b.weight @ b.estimate - (z * y).sum() / (z * z).sum()))
        assert b.weight.sum() == pytest.approx(1)
        assert b.weight @ b.estimate == pytest.approx((z * y).sum() / (z * z).sum())
    print(RUNS, worst)
