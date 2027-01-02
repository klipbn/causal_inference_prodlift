from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

import prodlift as lift
from tests.compare import same


def test_inverse_variance() -> None:
    a = lift.Effect(
        "experiment.mean", "y", "ATE", lift.Interval(1, -1, 3), se=1, claim=lift.Claim.CAUSAL
    )
    b = replace(a, absolute=lift.Interval(2, -2, 6), se=2).with_checks(
        lift.Check("design.srm", "fail", True)
    )
    for method in ("random", "fixed"):
        e = lift.meta.pool([a, b], method)
        assert e.meta["tau2"] == e.meta["i2"] == 0
        assert e.absolute.value == pytest.approx(1.2)
        assert e.claim == lift.Claim.ASSOCIATION
    shrunk = lift.experiment.shrinkage([a, b])
    assert all(e.absolute.value == pytest.approx(1.2) for e in shrunk)
    assert shrunk[0].claim == lift.Claim.ASSOCIATION
    for invalid in ([a], [a, replace(b, se=0)], [a, replace(b, se=None)]):
        with pytest.raises(lift.DataProblem):
            lift.meta.pool(invalid)


def test_families() -> None:
    frame = pd.DataFrame(
        {"v": np.arange(80) % 2, "y": np.arange(80) % 7 + 1.0, "d": np.arange(80) % 3 + 1.0}
    )
    metrics = (lift.Mean("a", "y"), lift.Ratio("b", "y", "d"), lift.Mean("c", "d"))
    t = lift.Trial(frame, "v", 0, metrics)
    results = lift.experiment.analyze(t, primary=("a", "c"))
    raw = [
        lift.experiment.mean(t, metric="a"),
        lift.experiment.ratio(t, metric="b"),
        lift.experiment.mean(t, metric="c"),
    ]
    assert [e.outcome for e in results] == ["a", "b", "c"]
    assert same([e.meta["p_raw"] for e in results], [e.p_value for e in raw])
    assert same(results[1].p_value, raw[1].p_value)
    assert [results[i].p_value for i in (0, 2)] == [
        e.p_value for e in lift.EffectTable(raw[::2]).adjust()
    ]
    with pytest.raises(lift.DataProblem):
        lift.experiment.analyze(t, primary=["unknown"])
    monitored = lift.experiment.analyze(t, sequential=True, primary=["b"])
    assert [e.level for e in monitored] == pytest.approx([0.975, 0.95, 0.975])


@pytest.mark.parametrize("bad", [False, True])
def test_trial_study(bad: bool) -> None:
    v = np.repeat([0, 1], [100, 30 if bad else 100])
    frame = pd.DataFrame({"v": v, "y": 10 * v + np.arange(len(v)) % 5})
    metrics = (lift.Mean("a", "y"),)
    t = lift.Trial(frame, "v", 0, metrics)
    for data in (frame, t.aggregates()):
        trial = lift.Trial(data, "v", 0, metrics)
        result = lift.Study(
            trial, question="Ship?", assignment="random", decision=lift.Decision(1, 1)
        ).run()
        assert result.verdict.code == ("no_claim" if bad else "ship")
        for e in (result.effect, lift.experiment.analyze(trial)[0]):
            assert e.method == "experiment.mean"
            assert e.claim == (lift.Claim.ASSOCIATION if bad else lift.Claim.CAUSAL)
            assert lift.design.srm(trial) in e.checks


def test_unsupported_automatic_trials() -> None:
    df = pd.DataFrame({"v": np.arange(60) % 3, "y": np.arange(60)})
    multi = lift.Trial(df, "v", 0, (lift.Mean("m", "y"),))
    quant = lift.Trial(multi.aggregates(), "v", 0, (lift.Quantile("m", "y", 0.5),))
    for t in (multi, quant):
        result = lift.Study(t, question="Effect?", assignment="random").run()
        assert result.effect is None and result.verdict.code == "no_claim"


def test_replay_synthesis() -> None:
    effects = [
        lift.Effect("experiment.mean", "y", "ATE", lift.Interval(x, x - 2, x + 2), se=1)
        for x in range(5)
    ]
    for e in (*lift.experiment.shrinkage(effects), lift.meta.pool(effects)):
        assert same(lift.rerun(e, effects), e)


@pytest.mark.sql
def test_sql_to_verdict() -> None:
    import duckdb

    frame = pd.DataFrame({"u": np.arange(260) // 2})
    frame["v"] = (frame.u >= 100).astype(int)
    frame["y"] = frame.u % 7 + frame.v * 10 + 1
    frame["d"] = frame.u % 3 + 1
    query = lift.sql.moments("events", unit="u", variant="v", metrics=["y", "d"], dialect="duckdb")
    with duckdb.connect() as db:
        db.register("events", frame)
        agg = lift.Aggregates.from_table(db.sql(query).df(), "v", ["y", "d"])
    metrics = (lift.Mean("m", "y"), lift.Ratio("r", "y", "d"))
    rows = lift.Trial(frame, "v", 0, metrics, unit="u")
    ref = lift.experiment.analyze(rows)
    for data in (rows.aggregates(), agg):
        results = lift.experiment.analyze(lift.Trial(data, "v", 0, metrics))
        for actual, expected in zip(results, ref, strict=True):
            assert actual.claim == expected.claim == lift.Claim.ASSOCIATION
            assert actual.method == expected.method
            assert (*actual.absolute, actual.se, actual.p_value) == pytest.approx(
                (*expected.absolute, expected.se, expected.p_value), abs=1e-9, rel=0
            )
        for m in metrics:
            trial = lift.Trial(data, "v", 0, (m,))
            result = lift.Study(
                trial, question="Ship?", assignment="random", decision=lift.Decision(1, 1)
            ).run()
            assert result.verdict.code == "no_claim"
            assert lift.design.srm(trial) in result.effect.checks


def test_phase_six_registry() -> None:
    from prodlift.core.i18n import messages

    methods = {
        "mean",
        "ratio",
        "cuped",
        "cupac",
        "quantile",
        "stratified",
        "cluster",
        "interaction",
        "cace",
        "sequential",
        "shrinkage",
    }
    phase_seven = {"experiment.holdout", "experiment.budget_split", "experiment.cannibalization"}
    registered = set(lift.methods("experiment").id)
    assert registered - phase_seven == {f"experiment.{m}" for m in methods}
    assert len(registered - phase_seven) == 11
    assert phase_seven <= registered
    assert not hasattr(lift.experiment, "cluster_ratio")
    for name in [*(f"experiment.{m}" for m in methods), "meta.pool"]:
        spec = lift.method(name)
        assert spec.tier in {"validated", "certified"}
        for lang in ("ru", "en"):
            assert set(spec.assumptions) <= messages(lang).keys()


@pytest.mark.parametrize(
    "name",
    [
        "mean",
        "ratio",
        "quantile",
        "cluster",
        "cace",
        "interaction",
        "stratified",
        "cuped",
        "cupac",
        "sequential",
    ],
)
def test_srm_gate(name: str) -> None:
    i = np.arange(160)
    v = (i >= 120).astype(int)
    frame = pd.DataFrame(
        {
            "v": v,
            "y": i % 7 + 20 * v,
            "d": i % 3 + 1,
            "x": i % 5,
            "b": i % 2,
            "c": i // 2,
            "seen": v,
        }
    )
    metric = lift.Mean("m", "y", ("x",)) if name == "cuped" else lift.Mean("m", "y")
    if name == "ratio":
        metric = lift.Ratio("m", "y", "d")
    if name == "quantile":
        metric = lift.Quantile("m", "y", 0.5)
    fields = {
        "cluster": {"cluster": "c"},
        "cace": {"exposed": "seen"},
        "stratified": {"strata": "b"},
    }
    options = {"interaction": {"other": "b"}, "cupac": {"features": ["x"]}}
    trial = lift.Trial(frame, "v", 0, (metric,), **fields.get(name, {}))
    effect = getattr(lift.experiment, name)(trial, metric="m", **options.get(name, {}))
    assert lift.design.srm(trial) in effect.checks
    assert effect.claim == lift.Claim.ASSOCIATION
    decision = lift.Decision(1, 1)
    assert (
        lift.decide.verdict(effect, lift.decide.money(effect, decision), decision).code
        == "no_claim"
    )
