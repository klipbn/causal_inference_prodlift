"""Coverage with independent binomial lag calibration and a delayed last period."""

import os
from dataclasses import replace

import numpy as np
import pandas as pd

import prodlift as lift


def test_delayed_panel() -> None:
    runs = int(os.environ.get("PRODLIFT_RUNS", "300"))
    rng = np.random.default_rng(42)
    i, t = np.indices((200, 5)).reshape(2, -1)
    g = np.where(i < 100, 3, 0)
    truth = 4
    results = []
    for _ in range(runs):
        # A stable 50% of events arrive immediately, the rest a day later.
        early = rng.binomial(50, 0.5, 105)
        history = pd.DataFrame(
            {
                "t": np.repeat(np.arange(-100, 5), 2),
                "lag": np.tile([0, 1], 105),
                "n": 50,
                "y": np.column_stack([early, 50 - early]).ravel(),
            }
        ).iloc[:-1]
        m = lift.longterm.maturity_from_table(
            history, cohort="t", lag="lag", exposed="n", value="y", horizon=2
        )
        y = rng.poisson((10 + truth * ((g > 0) & (t >= 3))) * np.where(t == 4, 0.5, 1.0))
        p = lift.Panel(pd.DataFrame({"i": i, "t": t, "y": y, "g": g}), "i", "t", "y", cohort="g")
        raw = lift.did.att_gt(p)
        e = lift.did.att_gt(replace(p, maturity=m, maturity_mode="correct"))
        results.append(
            (raw.absolute.value, e.absolute.value, e.se, e.absolute.low <= truth <= e.absolute.high)
        )
    raw, est, se, coverage = np.mean(results, axis=0)
    print(runs, raw, est, se, coverage)
    lo, hi, bias = (0.91, 0.985, 0.2) if runs < 2000 else (0.935, 0.965, 0.1)
    assert truth - raw > se
    assert abs(est - truth) <= bias * se
    assert lo <= coverage <= hi
