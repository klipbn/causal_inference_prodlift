from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

import prodlift as lift


def trial(g=40):
    c = np.repeat(np.arange(g), 100)
    z = c % 2
    df = pd.DataFrame({"c": c, "z": z, "y": c // 2 + z, "d": 1})
    return lift.Trial(df, "z", 0, (lift.Ratio("m", "y", "d"),), cluster="c")


def study(t):
    return lift.Study(t, question="Y?", assignment="random")


def test_review():
    t = trial()
    a = replace(t, metrics=(lift.Mean("m", "y"),))
    ref = lift.experiment.cluster(a, metric="m")
    assert ref.se == pytest.approx(1.84692, abs=1e-5)
    assert ref.p_value == pytest.approx(0.59128, abs=1e-5)
    for data, fn, inference in [
        (a, lift.experiment.mean, "cluster"),
        (t, lift.experiment.ratio, "cluster_delta"),
    ]:
        direct = fn(data, metric="m")
        assert lift.rerun(direct, data).to_json() == direct.to_json()
        for e in (direct, study(data).run().effect, lift.experiment.analyze(data)[0]):
            assert e.method == "experiment.cluster"
            assert e.inference == inference
            assert e.estimand == ("ATE" if data is a else "ratio_difference")
            assert ("positive_denominator" in e.assumptions) == (data is t)
            assert e.claim == "causal"
            assert e.se == pytest.approx(ref.se)
            assert e.p_value == pytest.approx(ref.p_value)
        s = study(data)
        s.declare("experiment." + fn.__name__, metric="m")
        e = s.run().effect
        assert e.se == pytest.approx(ref.se)
        assert e.claim != "causal"
        assert any(c.critical and c.status == "fail" for c in e.checks)


def test_many_srm():
    t = trial()
    t = replace(t, metrics=(*t.metrics, lift.Mean("a", "y")), expected_split={0: 0.9, 1: 0.1})
    r, a = lift.experiment.analyze(t)
    assert r.se == pytest.approx(a.se)
    for e in (r, a):
        assert e.claim != "causal"
        assert any(c.id == "design.srm" and c.status == "fail" for c in e.checks)


def test_small():
    t = trial(20)
    assert study(t).run().verdict.code == "no_claim"
    with pytest.raises(lift.NotIdentified):
        lift.experiment.ratio(t, metric="m")


def test_unsupported():
    t = replace(trial(), metrics=(lift.Quantile("q", "y", 0.5),))
    assert study(t).run().verdict.code == "no_claim"
    s = study(t)
    s.declare("experiment.quantile", metric="q", draws=10)
    for e in (
        s.run().effect,
        lift.experiment.quantile(t, metric="q", draws=10),
        lift.experiment.analyze(t)[0],
    ):
        assert e.claim != "causal"
        assert e.se is None and e.p_value is None
        assert any(c.critical and c.status == "fail" for c in e.checks)
    with pytest.raises(lift.DataProblem):
        lift.experiment.sequential(trial(), metric="m")


def test_explicit_small_and_cluster_entry():
    t = trial()
    e = lift.experiment.cluster(t, metric="m")
    assert e.method == "experiment.cluster"
    assert e.meta["tier"] == "certified"
    for method in ["experiment.ratio", "experiment.cluster"]:
        s = study(trial(29))
        s.declare(method, metric="m")
        r = s.run()
        assert r.verdict.code == "no_claim"
        assert any(c.critical and c.status == "fail" for c in r.plan.checks)


def test_multi_arm():
    t = trial(60)
    t = replace(t, data=t.rows().assign(z=lambda df: df.c % 3))
    s = study(t)
    s.declare("experiment.cluster", metric="m", variant=1)
    assert s.run().effect.claim == "causal"


@pytest.mark.parametrize("metric", [lift.Mean("m", "y"), lift.Ratio("m", "y", "d")])
def test_single_assignment(metric):
    t = trial()
    t = replace(
        t,
        data=t.rows().assign(z=lambda df: (df.c == 0).astype(int)),
        metrics=(metric,),
        expected_split={0: 39 / 40, 1: 1 / 40},
    )
    s = study(t).run()
    assert s.verdict.code == "no_claim"
    assert any(c.critical and c.status == "fail" for c in s.plan.checks)
    with pytest.raises(lift.NotIdentified):
        lift.experiment.analyze(t)


@pytest.mark.parametrize("g", [4, 6, 29, 30, 31, 40])
@pytest.mark.parametrize("control", [0, 1])
@pytest.mark.parametrize("metric", [lift.Mean("m", "y"), lift.Ratio("m", "y", "d")])
@pytest.mark.parametrize("spread", [False, True])
def test_constant_cluster_outcome(g, control, metric, spread):
    c = np.arange(g)
    if spread:
        c = np.repeat(c, 2 * np.where(c % 2, 6, 1 + c % 3))
    y = np.resize([0.0, 0.2], len(c)) if spread else 1.0
    df = pd.DataFrame({"c": c, "z": c % 2, "y": y, "d": 1})
    t = lift.Trial(df, "z", control, (metric,), cluster="c")
    ratio = isinstance(metric, lift.Ratio)
    fn = lift.experiment.ratio if ratio else lift.experiment.mean
    for entry in (fn, lift.experiment.cluster):
        with pytest.raises(lift.NotIdentified):
            entry(t, metric="m")
    with pytest.raises(lift.NotIdentified):
        lift.experiment.analyze(t)
    report = study(t).run()
    assert report.verdict.code == "no_claim"
    reason = "study.cluster_ratio" if ratio and g < 30 else "study.cluster_variance"
    assert any(check.id == reason and check.critical for check in report.plan.checks)


@pytest.mark.parametrize("g", [4, 6, 29, 30, 31, 40])
@pytest.mark.parametrize("metric", [lift.Mean("m", "y"), lift.Ratio("m", "y", "d")])
def test_cluster_location_invariance(g, metric):
    c = np.arange(g)
    df = pd.DataFrame({"c": c, "z": c % 2, "y": c % 7 + c % 2, "d": 1})
    t = lift.Trial(df, "z", 0, (metric,), cluster="c")
    shifted = replace(t, data=df.assign(y=df.y + 2**48))
    if isinstance(metric, lift.Ratio) and g < 30:
        with pytest.raises(lift.NotIdentified):
            lift.experiment.cluster(shifted, metric="m")
        return
    base = lift.experiment.cluster(t, metric="m", draws=399)
    e = lift.experiment.cluster(shifted, metric="m", draws=399)
    assert e.absolute == base.absolute
    assert e.se == base.se
    assert e.p_value == base.p_value


@pytest.mark.parametrize("metric", [lift.Mean("m", "y"), lift.Ratio("m", "y", "d")])
def test_no_variation_between_clusters_within_arms(metric):
    c = np.repeat(np.arange(40), 2)
    df = pd.DataFrame({"c": c, "z": c % 2, "y": c % 2 + np.tile([-1, 1], 40), "d": 1})
    t = lift.Trial(df, "z", 0, (metric,), cluster="c")
    with pytest.raises(lift.NotIdentified):
        lift.experiment.cluster(t, metric="m")


@pytest.mark.parametrize("control", [0, 1])
def test_constant_fraction(control):
    c = np.arange(40)
    z = c % 2
    y = np.where(z, 5, 1 + c // 2 % 3)
    df = pd.DataFrame({"c": c, "z": z, "y": y, "d": 49 * y})
    t = replace(trial(), data=df, control=control)
    for entry in (lift.experiment.cluster, lift.experiment.ratio):
        with pytest.raises(lift.NotIdentified):
            entry(t, metric="m")
    with pytest.raises(lift.NotIdentified):
        lift.experiment.analyze(t)
    report = study(t).run()
    assert report.verdict.code == "no_claim"
    assert any(c.id == "study.cluster_variance" and c.critical for c in report.plan.checks)


@pytest.mark.parametrize("control", [0, 1])
def test_weighted_ratio_shift(control):
    c = np.arange(40)
    df = pd.DataFrame({"c": c, "z": c % 2, "y": c % 7 + c % 2, "d": c % 9 + 1})
    t = replace(trial(), data=df, control=control)
    shifted = replace(t, data=df.assign(y=df.y + 2**48 * df.d))
    base = lift.experiment.cluster(t, metric="m")
    for e in (
        lift.experiment.cluster(shifted, metric="m"),
        lift.experiment.ratio(shifted, metric="m"),
        study(shifted).run().effect,
        lift.experiment.analyze(shifted)[0],
    ):
        assert (e.absolute, e.se, e.p_value) == (base.absolute, base.se, base.p_value)


def test_near_proportional_ratio():
    c = np.repeat(np.arange(40), 2)
    y = np.ones(len(c))
    y[3] = np.nextafter(1.0, 2.0)
    df = pd.DataFrame({"c": c, "z": c % 2, "y": y, "d": 49})
    e = lift.experiment.cluster(replace(trial(), data=df), metric="m")
    assert e.absolute.value == np.spacing(1.0) / (40 * 49)
    assert e.se > 0


@pytest.mark.parametrize("g", [4, 6, 29, 30, 40])
def test_distinct_cluster_means_below_one_ulp(g):
    c = np.repeat(np.arange(g), 2)
    y = np.resize([1.0, 3.0], len(c))
    y[2] = np.nextafter(1.0, 2.0)
    df = pd.DataFrame({"c": c, "z": c % 2, "y": y, "d": 1})
    t = lift.Trial(df, "z", 0, (lift.Mean("m", "y"),), cluster="c")
    e = lift.experiment.cluster(t, metric="m", draws=399)
    assert e.absolute.value == np.spacing(1.0) / (2 * (g // 2))
    assert e.se > 0


def test_small_cluster_permutations_preserve_exact_contrast() -> None:
    c = np.repeat(np.arange(4), 2)
    y = np.array([0.0, 0.0, np.nextafter(1.0, 2.0), 3.0, 4.0, 4.0, 1.0, 3.0]) * 2**54
    df = pd.DataFrame({"c": c, "z": c % 2, "y": y})
    for shift in range(len(c)):
        rows = df.iloc[np.roll(np.arange(len(c)), shift)]
        t = lift.Trial(rows, "z", 0, (lift.Mean("m", "y"),), cluster="c")
        e = lift.experiment.cluster(t, metric="m")
        assert e.absolute.value == 1.0
        assert e.absolute.low <= 1.0 <= e.absolute.high


def test_wild_warning() -> None:
    c = np.repeat(np.arange(8), [2, 4, 8, 16] * 2)
    df = pd.DataFrame({"c": c, "z": c // 4, "y": np.sin(c)})
    data = lift.Trial(df, "z", 0, (lift.Mean("m", "y"),), cluster="c")
    e = lift.experiment.mean(data, metric="m")
    assert e.inference == "wild_cluster_permutation"
    assert e.meta["min_p_value"] == 2 / 70
    assert {"complete_cluster_randomization", "constant_additive_effect"} <= set(e.assumptions)
    assert lift.rerun(e, data).to_json() == e.to_json()
    (warning,) = [check for check in e.checks if check.id == "experiment.wild_unequal"]
    assert warning.status == "warn"
    for lang in ("ru", "en"):
        assert warning.text(lang) in e.summary(lang)


@pytest.mark.parametrize("g", [6, 8, 16, 29, 30])
def test_unequal_resolution(g: int) -> None:
    c = np.repeat(np.arange(g), 1 + np.arange(g) % 3)
    z = c % 2
    df = pd.DataFrame({"c": c, "z": z, "y": c + 1000 * z})
    t = lift.Trial(df, "z", 0, (lift.Mean("m", "y"),), cluster="c")
    e = lift.experiment.cluster(t, metric="m", draws=399)
    if g == 30:
        assert e.inference == "cluster" and e.claim == "causal"
    elif g >= 16:
        assert e.claim != "causal" and "min_p_value" not in e.meta
        assert any(k.critical and k.status == "fail" for k in e.checks)
    else:
        assert e.p_value == (2 / 20 if g == 6 else 2 / 70)
        assert e.absolute.low <= e.meta["wild_low"] <= e.meta["wild_high"] <= e.absolute.high
        if g == 6:
            assert e.absolute.low == -np.inf and e.absolute.high == np.inf
