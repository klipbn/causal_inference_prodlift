import os
from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.special import stdtr
from scipy.stats import t

import prodlift as lift
from prodlift.core import registry
from prodlift.design import backtest


def nearest(y, units):
    pool = np.delete(np.arange(len(y)), units)
    gap = y[units[0], -12:] - y[pool, -12:]
    return [pool[gap.std(1).argmin()]]


def score(y):
    d = y[0] - y[1]
    before = d[-18:-6]
    return (d[-6:].mean() - before.mean()) / (before.std(ddof=1) * np.sqrt(1 / 6 + 1 / 12))


def test_control_selection(monkeypatch):
    lift.methods()
    for name in ("_specs", "_functions"):
        monkeypatch.setattr(registry, name, getattr(registry, name).copy())
    critical = t.ppf(0.975, 11)

    @registry.method(id="test.gap", needs=lift.PanelArrays)
    def gap(a):
        v = score(a.Y)
        return lift.Effect(
            "test.gap",
            "y",
            "t",
            lift.Interval(v, v - critical, v + critical),
            p_value=2 * stdtr(11, -abs(v)),
        )

    rng = np.random.default_rng(3)
    hits = np.zeros(3)
    runs = max(800, int(os.getenv("PRODLIFT_RUNS", "300")))
    for _ in range(runs):
        common = 0.3 * rng.normal(size=(2, 60)).cumsum(1)
        noise = rng.normal(size=(31, 60))
        for j in range(1, 60):
            noise[:, j] += 0.6 * noise[:, j - 1]
        y = rng.uniform(size=(31, 2)) @ common + noise
        df = pd.DataFrame(
            {
                "i": np.repeat(np.arange(31), 60),
                "t": np.tile(np.arange(60), 31),
                "y": y.ravel(),
                "g": np.repeat([54] + [0] * 30, 60),
            }
        )
        p = lift.Panel(df, "i", "t", "y", cohort="g")
        b = backtest(p, "test.gap", 6, effects=(0,), select=nearest, min_pre=18, step=6)
        assert len(b.runs) == 31 * len(range(18, 49, 6))
        stat = score(y[[0, *nearest(y[:, :54], (0,))]])
        random = score(y[[0, 1 + rng.integers(30)]])
        hits += [abs(stat) > critical, abs(random) > critical, b.p_value(stat) <= 0.05]
    print(runs, hits / runs)
    assert hits[0] / runs > 0.4 and 0.03 <= hits[2] / runs <= (0.065 if runs >= 2000 else 0.07)
    assert hits[1] < hits[0]


def test_sim_panel():
    n = int(os.getenv("PRODLIFT_RUNS", "300"))
    p = lift.sim.panel(n=25, periods=100, start=90, treated=1, staggered=False).data
    effects = (0, 0.05, 0.5)
    b = backtest(p, "synth.sdid", 3, effects=effects, max_runs=n, seed=1)
    direct = []
    for row in b.runs.itertuples():
        f = p.data.loc[p.data.t < row.start + 3].copy()
        f["g"] = np.where(f.unit.isin(row.treated), row.start, 0)
        f.loc[(f.g > 0) & (f.t >= row.start), "y"] *= 1 + row.effect
        e = lift.synth.sdid(replace(p, data=f))
        assert len(e.tables["placebo"]) == 24
        direct.append(e.p_value < 0.05)
    power = np.reshape(direct, (-1, 3)).mean(0)
    assert len(direct) == 3 * n
    print(len(direct) // 3, b.size, b.power, b.mde, b.coverage)
    np.testing.assert_allclose([b.power[x] for x in effects], power, atol=0.03)
    assert b.size <= (0.085 if n <= 300 else 0.065)
    assert b.coverage >= (0.91 if n <= 300 else 0.935)
    assert abs(b.size - power[0]) <= 0.03
    assert b.mde == next(x for x, v in zip(effects, power, strict=True) if v >= 0.8)
