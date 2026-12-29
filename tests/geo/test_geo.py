import pytest

import prodlift as pl


@pytest.mark.parametrize("spend", [0, 1e-16, (2, 3, 0)])
def test_weak_spend(spend: float | tuple[int, ...]) -> None:
    p = pl.sim.panel(n=40, periods=12, start=8, treated=10, staggered=False).data
    e = pl.geo.lift(p, spend, "did.twfe")
    assert e.iroas is None
    assert any(
        c.id == "geo.weak" and c.status == "warn" and c.text("ru") != c.text("en") for c in e.checks
    )


def test_disjoint_replay() -> None:
    from dataclasses import replace

    import numpy as np

    p = pl.sim.panel(n=30, periods=40, start=32, treated=1, staggered=False).data.history()
    time = p.data[p.time].unique()
    mid = len(time) // 2
    f = p.data.copy()
    f.loc[f[p.time] >= time[mid], p.outcome] += 10000
    params = {"inference": "jackknife", "unit_weights": False, "time_weights": False}

    def plan(history: pl.Panel) -> pl.geo.GeoDesign:
        return pl.geo.design(history, 10, [2, 3], candidates=3, params=params, effects=(0.001, 0.1))

    a, b = plan(p), plan(replace(p, data=f))
    assert (a.test, a.horizon) == (b.test, b.horizon)
    assert a.mde != b.mde and b.mde == 0.001
    held = p.window(time[mid], time[-1])
    ids = tuple(np.flatnonzero(np.isin(held.arrays().units, a.test)).tolist())
    ref = pl.design.backtest(
        held,
        "synth.sdid",
        a.horizon,
        10,
        fixed_units=ids,
        params=params,
        effects=(0.001, 0.1),
        min_pre=mid // 2,
    )
    assert (ref.size, ref.mde) == (a.size, a.mde)
    assert set(ref.runs.treated) == {a.test}


def test_conformal_uncertain_spend() -> None:
    p = pl.sim.panel(n=40, periods=60, start=59, treated=1, staggered=False).data
    e = pl.geo.lift(p, (100, 2, 0), "synth.sc", params={"inference": "conformal"})
    assert e.total == e.absolute and e.iroas is None
    assert any(
        c.id == "geo.no_se" and c.status == "warn" and c.text("ru") != c.text("en")
        for c in e.checks
    )
