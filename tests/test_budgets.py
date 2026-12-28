"""Run separately with pytest -qs tests/test_budgets.py -m slow."""

from time import perf_counter

import numpy as np
import pandas as pd
import pytest

import prodlift as lift


@pytest.mark.slow
def test_att_gt_budget() -> None:
    i, t = np.repeat(np.arange(200_000), 10), np.tile(np.arange(10), 200_000)
    g = np.choose(i % 4, [0, 3, 5, 7])
    y = np.random.default_rng(0).normal(size=i.size) + ((g > 0) & (t >= g))
    p = lift.Panel(pd.DataFrame({"i": i, "t": t, "g": g, "y": y}), "i", "t", "y", cohort="g")
    start = perf_counter()
    e = lift.did.att_gt(p)
    elapsed = perf_counter() - start
    print(elapsed, e.absolute)
    assert e.absolute.value == pytest.approx(1, abs=0.02)
    assert elapsed <= 5
