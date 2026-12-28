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


@pytest.mark.slow
def test_sc_budget() -> None:
    df = lift.data.load("prop99")
    df["g"] = np.where(df.State == "California", 1989, 0)
    panel = lift.Panel(df, "State", "Year", "PacksPerCapita", cohort="g")
    assert panel.arrays().Y.shape == (39, 31)
    sc = lift.synth.sc
    start = perf_counter()
    e = sc(panel, inference="placebo")
    elapsed = perf_counter() - start
    print("SC seconds", elapsed)
    assert e.tables["placebo"].unit.nunique() == 39
    assert e.p_value == 3 / 39
    assert elapsed <= 1
