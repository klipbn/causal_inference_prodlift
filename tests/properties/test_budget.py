import numpy as np
import pandas as pd
import pytest

import prodlift as lift
from prodlift import experiment as ex
from tests.compare import same


def study(t):
    return lift.Study(t, question="Lift?", assignment="random", shared_budget=True)


def test_market_plan():
    t = lift.sim.market().data
    s = study(t)
    assert s.plan().recommended == "experiment.budget_split"
    assert s.run().effect.claim == "causal"
    s.declare("experiment.mean", metric="y")
    e = s.run().effect
    assert e.claim == "association"
    assert any(c.id == "study.budget" and c.critical and c.status == "fail" for c in e.checks)
    for name in ("y", "split"):
        if name == "split":
            t.data.loc[0, "allocation"] *= 0.99
        assert ex.budget_split(t, metric=name).claim == "association"


def test_unequal_shares():
    t = lift.sim.market().data
    f = t.data
    f["traffic"] = np.where(f.d == 0, 0.95, 0.05)
    f["allocation"] = f.traffic * f.budget
    f["split"] = f.allocation * 0.5
    f["y"] = f.split * (1 + f.d)
    e = ex.budget_split(t, metric="y", spend="split")
    assert e.relative.value == pytest.approx(1)
    assert any(c.status == "warn" and c.id == "budget.small" for c in e.checks)


def test_joint():
    a, b = np.random.default_rng(1).normal(size=(2, 100))
    f = pd.DataFrame({"d": np.arange(100) % 2, "a": a, "b": b - a, "total": b})
    t = lift.Trial(f, "d", 0, tuple(lift.Mean(k, k) for k in ("a", "b", "total")))
    s = lift.Study(t, question="Net?", assignment="random")
    s.declare("experiment.cannibalization", own="a", siblings=["b"])
    r = s.run()
    e = ex.mean(t, metric="total")
    assert len(r.neighbours) == 3
    assert sum(x.absolute.value for x in r.neighbours[:-1]) == pytest.approx(
        e.absolute.value, abs=1e-9
    )
    assert r.effect.se == pytest.approx(e.se)
    assert same(lift.rerun(r.effect, t).absolute, r.effect.absolute)


def test_market_safeguards():
    t = lift.sim.market().data
    assert ex.mean(t, metric="y").claim == "association"
    assert (
        lift.Study(t, question="Lift?", assignment="random").plan().recommended
        == "experiment.budget_split"
    )
    t.data.loc[1, "split"] = t.data.loc[1, "budget"]
    assert ex.budget_split(t, metric="split").claim == "association"
    t.data.loc[1, "advertiser"] = 0
    with pytest.raises(lift.DataProblem):
        ex.budget_split(t, metric="split")


def test_holdout_declaration():
    f = pd.DataFrame({"d": [0, 0, 1, 1], "m": [1, 2, 3, 4]})
    t = lift.Trial(f, "d", 0, (lift.Mean("m", "m"),))
    s = lift.Study(t, question="Launches?", assignment="random")
    s.declare("experiment.holdout", metric="m")
    e = s.run().effect
    assert e.total.value == 4
    assert e.claim == "causal"
    assert same(lift.rerun(e, t).total, e.total)


def test_paired_precision():
    t = lift.sim.market(n=64).data
    f = t.data
    f["split"] = f.allocation * 0.5 + f.d * np.arange(len(f)) * 1e-10
    a, b = f.groupby("d").split.apply(np.array)
    e = ex.budget_split(t, metric="split")
    assert e.se == pytest.approx((b - a).std(ddof=1) / np.sqrt(len(a)), rel=1e-9, abs=0)


@pytest.mark.parametrize(("lang", "source"), [("en", "g"), ("ru", "d")])
def test_shared_budget_panel(lang: str, source: str) -> None:
    p = lift.sim.panel(60, 30, start=24, treated=10, staggered=False, seed=93).data
    if source == "d":
        p = lift.Panel(p.data, "unit", "t", "y", treated="d", covariates=("x",))
    s = lift.Study(p, question="Lift?", assignment="random", shared_budget=True, lang=lang)
    plan = s.plan()
    assert plan.source == source and plan.start == 24
    rows = plan.table.set_index("method")
    assert plan.recommended == "geo.lift" and plan.executable
    assert rows.at["experiment.mean", "status"] == "excluded"
    assert rows.at["experiment.mean", "reason_key"] == "budget"
    assert rows.at["experiment.mean", "reason"]
    assert rows.at["experiment.budget_split", "status"] == "excluded"
    assert s.run().effect.claim == "association"
    s.declare("geo.lift", spend=120)
    e = s.run().effect
    assert same(e.absolute, lift.geo.lift(p, 120).absolute)
    assert e.claim == "association"
    assert any(c.id == "study.geo_budget" and c.critical and c.status == "fail" for c in e.checks)


def test_shared_budget_panel_without_donors() -> None:
    p = lift.sim.panel(60, 30, start=24, treated=60, staggered=False, seed=93).data
    s = study(p)
    assert not s.plan().executable
    assert s.run().verdict.code == "no_claim"
