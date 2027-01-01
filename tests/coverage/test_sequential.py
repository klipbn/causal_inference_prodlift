import os

import numpy as np
import pandas as pd
import pytest

from prodlift.core.contracts import Mean, Ratio, Trial
from prodlift.experiment import sequential
from prodlift.experiment.sequential import _interval


def test_monitoring():
    """Count paths crossing at least once, with independent randomized arms."""
    runs = int(os.getenv("PRODLIFT_RUNS", "300"))
    rng = np.random.default_rng(42)
    n = np.arange(100, 10001, 100)
    hits = np.zeros(3, dtype=int)
    for run in range(runs):
        x, noise = rng.normal(size=(2, 2, 10000))
        d = 1 + rng.random(size=x.shape)
        y = x + noise

        def avg(a):
            return a.cumsum(axis=1)[:, 99::100] / n

        def var(a):
            return avg(a * a) - avg(a) ** 2

        cross = avg(y * x) - avg(x) * avg(y)
        slope = (avg(y * x).mean(0) - avg(y).mean(0) * avg(x).mean(0)) / (
            avg(x * x).mean(0) - avg(x).mean(0) ** 2
        )
        r = avg(y) / avg(d)
        vr = (var(y) + r * r * var(d) - 2 * r * (avg(y * d) - avg(y) * avg(d))) / avg(d) ** 2
        for j, (m, v) in enumerate(
            [
                (avg(y), var(y)),
                (r, vr),
                (avg(y) - slope * avg(x), var(y) + slope**2 * var(x) - 2 * slope * cross),
            ]
        ):
            se = np.sqrt(v.sum(axis=0) / (n - 1))
            for k, size in enumerate(n):
                interval = _interval(m[1, k] - m[0, k], se[k], 2 * int(size), 0.95, 20000)
                if k == 0 or (run == 0 and k in (49, 99)):
                    frame = pd.DataFrame(
                        {
                            "v": np.repeat([0, 1], size),
                            "y": y[:, :size].ravel(),
                            "x": x[:, :size].ravel(),
                            "d": d[:, :size].ravel(),
                        }
                    )
                    metric = (Mean("m", "y"), Ratio("m", "y", "d"), Mean("m", "y", ("x",)))[j]
                    actual = sequential(
                        Trial(frame, "v", 0, (metric,)), metric="m", planned_n=20000
                    )
                    assert actual.absolute == pytest.approx(interval, abs=1e-9, rel=0)
                if not interval.low <= 0 <= interval.high:
                    hits[j] += 1
                    break
    print("mean ratio cuped", hits, runs)
    assert max(hits) / runs <= 0.05
