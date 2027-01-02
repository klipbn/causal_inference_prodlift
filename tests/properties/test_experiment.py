import numpy as np
import pandas as pd
import pytest

import prodlift as lift
from prodlift import experiment
from tests.compare import same


@pytest.mark.parametrize(
    "metric", [lift.Mean("m", "y"), lift.Ratio("m", "y", "d"), lift.Quantile("m", "y", 0.75)]
)
def test_arms(metric):
    name = type(metric).__name__.lower()
    fn = getattr(experiment, name)
    frame = pd.DataFrame(
        {"v": np.repeat(["B", "A", "C"], 10), "y": np.arange(1, 31), "d": 2, "s": [0, 1] * 15}
    )
    trial = lift.Trial(frame, "v", "B", (metric,), strata="s")
    with pytest.raises(lift.DataProblem):
        fn(trial, metric="m")
    for arm in ["B", "unknown"]:
        with pytest.raises(lift.DataProblem):
            fn(trial, metric="m", variant=arm)
    e = fn(trial, metric="m", variant="C")
    assert e.absolute.value == (10 if name == "ratio" else 20)
    assert same(lift.rerun(e, trial), e)
    summary = lift.Trial(trial.aggregates(), "v", "B", (metric,), strata="s")
    if name == "quantile":
        assert e.observed == 27.75
        with pytest.raises(lift.DataProblem):
            fn(summary, metric="m", variant="C")
    else:
        agg = fn(summary, metric="m", variant="C")
        assert agg.absolute == pytest.approx(e.absolute, abs=1e-9)
        assert agg.relative == pytest.approx(e.relative, abs=1e-9)
        assert agg.se == pytest.approx(e.se, abs=1e-9)
        assert agg.p_value == pytest.approx(e.p_value, abs=1e-9)
    study = lift.Study(trial, question="Y?", assignment="random")
    study.declare("experiment." + name, metric="m", variant="C")
    result = study.run().effect
    assert same(result.absolute, e.absolute)
    assert result.claim == lift.Claim.CAUSAL
    pair = lift.Trial(frame.iloc[:20], "v", "B", (metric,))
    assert (
        lift.Study(pair, question="Y?", assignment="random").run().effect.method
        == "experiment." + name
    )


def test_unbounded():
    trial = lift.Trial(
        pd.DataFrame({"v": [0, 0, 1, 1], "y": [-1, 1, 1, 2]}), "v", 0, (lift.Mean("m", "y"),)
    )
    e = experiment.mean(trial, metric="m")
    assert e.relative is None
    assert any(c.id == "stats.unbounded" and c.status == "warn" for c in e.checks)


@pytest.mark.parametrize(
    "g,mode",
    [
        (4, "permutation"),
        (6, "wild_cluster_permutation"),
        (8, "wild_cluster"),
        (29, "wild_cluster"),
        (30, "cluster"),
    ],
)
def test_cluster_switch(g, mode):
    from prodlift.stats.linear import ols

    c = np.repeat(np.arange(g), 3 if g == 8 else np.arange(g) % 4 + 2)
    z = c % 2
    y = np.random.default_rng(42).normal(size=len(z)) + z
    t = lift.Trial(
        pd.DataFrame({"c": c, "z": z, "y": y}), "z", 0, (lift.Mean("m", "y"),), cluster="c"
    )
    e = experiment.cluster(t, metric="m", draws=399)
    fit = ols(y, np.column_stack([np.ones(len(z)), z]), cluster=c, vcov="cluster")
    assert e.inference == mode
    np.testing.assert_allclose(
        [e.absolute.value, e.se], [fit.coef[1], np.sqrt(fit.cov[1, 1])], atol=1e-10
    )
    assert same(lift.rerun(e, t), e)
    if g == 4:
        assert e.p_value >= 1 / 6 and np.isneginf(e.absolute.low)


def test_selection():
    from prodlift.stats.linear import tsls

    rng = np.random.default_rng(42)
    z = np.repeat([0, 1], 2000)
    activity = np.tile(rng.normal(size=2000), 2)
    y = activity + rng.normal(scale=0.1, size=len(z))
    d = z * (activity > 0)
    t = lift.Trial(
        pd.DataFrame({"d": d, "z": z, "y": y}), "z", 0, (lift.Mean("m", "y"),), exposed="d"
    )
    e = experiment.cace(t, metric="m")
    iv = tsls(y, d[:, None], np.ones((len(z), 1)), z[:, None])
    itt = experiment.mean(t, metric="m").absolute.value
    assert e.meta["itt"] == pytest.approx(itt)
    assert abs(e.absolute.value - itt / d[z == 1].mean()) < 1e-9
    assert abs(iv.coef[-1] - e.absolute.value) < 1e-9
    assert e.absolute.low <= 0 <= e.absolute.high
    naive = lift.Trial(t.rows(), "d", 0, t.metrics)
    assert experiment.mean(naive, metric="m").absolute.low > 0


@pytest.mark.parametrize(("share", "claim"), [(0.02, "association"), (0.6, "causal")])
def test_weak_exposure_change_is_not_causal(share, claim):
    from scipy.stats import ttest_ind

    rng = np.random.default_rng(7)
    z = rng.integers(2, size=1500)
    u = rng.normal(size=len(z))
    # Exposure follows the outcome, so a small change cannot separate the two.
    d = (u + rng.normal(size=len(z)) < share * 2 * z).astype(int)
    t = lift.Trial(
        pd.DataFrame({"d": d, "z": z, "y": u}), "z", 0, (lift.Mean("m", "y"),), exposed="d"
    )
    e = experiment.cace(t, metric="m")
    f = ttest_ind(d[z == 1], d[z == 0], equal_var=False).statistic ** 2
    assert e.meta["first_stage_f"] == pytest.approx(f) and (f < 10) == (claim == "association")
    assert e.claim == claim
    weak = [c for c in e.checks if c.id == "experiment.weak"]
    assert len(weak) == (claim == "association")
    for c in weak:
        assert c.status == "fail" and c.critical and c.statistic == pytest.approx(f)
        assert "iv.anderson_rubin" in e.summary("en") and "iv.anderson_rubin" in e.summary("ru")


def test_full_compliance_is_strong():
    z = np.repeat([0, 1], 20)
    frame = pd.DataFrame({"d": z, "z": z, "y": np.arange(40.0)})
    t = lift.Trial(frame, "z", 0, (lift.Mean("m", "y"),), exposed="d")
    e = experiment.cace(t, metric="m")
    assert e.meta["first_stage_f"] == np.inf and e.claim == "causal"
    assert lift.Effect.from_json(e.to_json()).meta["first_stage_f"] == np.inf


def test_interaction_unbalanced():
    from prodlift.stats.linear import ols

    rng = np.random.default_rng(64)
    z, b = rng.integers(2, size=(2, 200))
    y = z + b - 3 * z * b + (1 + b) * rng.normal(size=len(z))
    t = lift.Trial(pd.DataFrame({"z": z, "b": b, "y": y}), "z", 0, (lift.Mean("m", "y"),))
    e = experiment.interaction(t, metric="m", other="b")
    fit = ols(y, np.column_stack([np.ones(len(z)), z, b, z * b]), vcov="HC2")
    assert abs(e.absolute.value - fit.coef[3]) < 1e-9
    assert abs(e.se**2 - fit.cov[3, 3]) < 1e-9


def test_assignment_checks():
    df = pd.DataFrame({"z": [0, 1] * 4, "c": [0, 0, 1, 1] * 2, "y": range(8), "d": 0})
    t = lift.Trial(df, "z", 0, (lift.Mean("m", "y"),), cluster="c", exposed="d")
    with pytest.raises(lift.DataProblem):
        experiment.cluster(t, metric="m")
    with pytest.raises(lift.NotIdentified):
        experiment.cace(t, metric="m")
    with pytest.raises(lift.DataProblem):
        experiment.interaction(t, metric="m", other="y")
