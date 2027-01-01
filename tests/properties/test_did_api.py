import inspect

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm
from scipy.stats import t as student

import prodlift as lift


def test_api() -> None:
    from prodlift.core.registry import candidates

    frame = lift.methods("did")
    auto = {spec.id for spec in candidates()}
    assert "did.continuous" not in auto
    assert set(frame.query("tier=='experimental'").id).isdisjoint(auto)
    assert frame.kind.value_counts().to_dict() == {"estimator": 12, "diagnostic": 3}
    for row in frame.itertuples():
        f = getattr(lift.did, row.id.split(".")[1])
        params = inspect.signature(f).parameters
        assert all(p.kind == p.KEYWORD_ONLY for p in list(params.values())[1:]), row.id
        if row.kind == "estimator":
            assert params["level"].default == 0.95 and params["seed"].default == 0


def test_intervals() -> None:
    i, t = np.repeat(np.arange(120), 8), np.tile(np.arange(8), 120)
    d = (i % 2 == 1) & (t >= 4)
    df = pd.DataFrame(
        {
            "i": i,
            "t": t,
            "y": 20 + d + np.random.default_rng(2).normal(size=len(i)),
            "d": d.astype(int),
            "x": d * (1 + i % 3),
            "a": i // 2 % 2,
        }
    )
    for row in lift.methods("did").query("kind=='estimator'").itertuples():
        name = row.id.split(".")[1]
        data = df[df.t.isin([3, 4])] if name in ("triple", "two_by_two") else df
        p = lift.Panel(data, "i", "t", "y", treated="d")
        if name == "staggered_random":
            p = lift.sim.panel(120, 8, start=3).data
        kw = {"triple": {"eligible": "a"}, "continuous": {"dose": "x"}}.get(name, {})
        f = getattr(lift.did, name)
        e = f(p, level=0.8, seed=1, **kw)
        assert e.level == 0.8 and e.se > 0
        q = student.ppf(0.9, 118) * np.sqrt(120 / 118) if name == "att_gt" else norm.ppf(0.9)
        if name == "staggered_random":
            waves = p.data.groupby(p.cohort)[p.unit].nunique().loc[lambda n: np.isfinite(n.index)]
            history = waves.index - p.data[p.time].min()
            slopes = np.minimum(history, np.sqrt(waves).astype(int)).sum()
            q = student.ppf(0.9, 120 - len(waves) - 1 - slopes)
        assert e.absolute.high - e.absolute.low == pytest.approx(2 * q * e.se)
        if name in ("continuous", "switchers"):
            table = next(iter(e.tables.values()))
            np.testing.assert_allclose(table.high - table.low, 2 * norm.ppf(0.9) * table.se)
            assert e.relative.high < f(p, **kw).relative.high
        with pytest.raises(lift.DataProblem):
            f(p, level=1, **kw)


def test_heterogeneous() -> None:
    i, t = np.repeat(np.arange(1200), 6), np.tile(np.arange(6), 1200)
    g = np.choose(i % 3, [0, 2, 4])
    y = np.random.default_rng(7).normal(size=len(i)) + np.where((g > 0) & (t >= g), 2 * (t - g), 0)
    p = lift.Panel(pd.DataFrame({"i": i, "t": t, "g": g, "y": y}), "i", "t", "y", cohort="g")
    truth = (0 + 2 + 4 + 6 + 0 + 2) / 6
    for f in [lift.did.twfe, lift.did.att_gt, lift.did.imputation, lift.did.staggered_random]:
        ci = f(p).absolute
        assert bool(ci.low <= truth <= ci.high) == (f != lift.did.twfe)


def test_small_clusters() -> None:
    i, t = np.indices((240, 6)).reshape(2, -1)
    d = pd.DataFrame(
        {
            "i": i,
            "t": t,
            "g": np.choose(i % 3, [0, 2, 4]),
            "c": i // 16,
            "y": np.random.default_rng(5).normal(size=len(i)),
        }
    )
    e = lift.did.att_gt(lift.Panel(d, "i", "t", "y", cohort="g", cluster="c"))
    assert (e.absolute.high - e.absolute.value) / e.se == pytest.approx(
        student.ppf(0.975, 14) * np.sqrt(15 / 14)
    )
    assert e.p_value == pytest.approx(
        2 * student.sf(abs(e.absolute.value / e.se) * np.sqrt(14 / 15), 14)
    )


def test_switchers_cluster_correction() -> None:
    i, t = np.indices((120, 3)).reshape(2, -1)
    y = np.random.default_rng(9).normal(size=(120, 3))
    d = pd.DataFrame(
        {"i": i, "t": t, "d": ((i % 2 == 1) & (t == 2)).astype(int), "c": i // 8, "y": y.ravel()}
    )
    e = lift.did.switchers(lift.Panel(d, "i", "t", "y", treated="d", cluster="c"))
    delta = (y[:, 2] - y[:, 1]).reshape(15, 4, 2)
    gaps = delta[:, :, 1].mean(1) - delta[:, :, 0].mean(1)
    assert e.se == pytest.approx(gaps.std(ddof=1) / np.sqrt(len(gaps)))
    assert e.tables["event"].se.iloc[-1] == pytest.approx(e.se)


def test_att_gt_balanced_pair() -> None:
    from scipy.stats import ttest_ind

    i, t = np.indices((40, 2)).reshape(2, -1)
    changes = np.random.default_rng(12).normal(size=40)
    d = pd.DataFrame({"i": i, "t": t, "d": t * (i >= 20), "y": t * changes[i]})
    e = lift.did.att_gt(lift.Panel(d, "i", "t", "y", treated="d"))
    ref = ttest_ind(changes[20:], changes[:20])
    assert e.p_value == pytest.approx(ref.pvalue)
    assert e.absolute.low == pytest.approx(ref.confidence_interval().low)
