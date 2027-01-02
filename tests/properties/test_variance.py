import numpy as np
import pandas as pd
import pytest

import prodlift as lift
from prodlift import experiment
from tests.compare import same


def sample():
    x, z, y = np.random.default_rng(93).normal(size=(3, 4000))
    return pd.DataFrame(
        {
            "x": x,
            "z": z,
            "y": 10 + x + z + y,
            "v": np.arange(len(x)) % 2,
            "s": np.arange(len(x)) % 3,
            "d": 2 + abs(z),
        }
    )


def test_gain():
    df = sample()
    t = lift.Trial(df, "v", 0, (lift.Mean("m", "y", ("x",)),), strata="s")
    rho = df.x.corr(df.y)
    plain = experiment.mean(t, metric="m")
    e = experiment.cuped(t, metric="m")
    print(e.se, plain.se * np.sqrt(1 - rho**2))
    assert e.se == pytest.approx(plain.se * np.sqrt(1 - rho**2), rel=0.03)
    one = lift.Trial(df.assign(s=1), "v", 0, t.metrics, strata="s")
    assert experiment.stratified(one, metric="m").absolute == pytest.approx(plain.absolute)


@pytest.mark.parametrize(
    "metric", [lift.Mean("m", "y", ("x", "z")), lift.Ratio("m", "y", "d", ("x", "z"))]
)
def test_moments(metric):
    df = sample()
    df.loc[:499, "x"] = np.nan
    t = lift.Trial(df, "v", 0, (metric,), strata="s")
    summary = lift.Trial(t.aggregates(), "v", 0, t.metrics, strata="s")
    for fn in (experiment.cuped, experiment.stratified):
        e = fn(t, metric="m")
        a = fn(summary, metric="m")
        assert e.n["units"] == len(df)
        assert (*e.absolute, e.se, e.p_value, *e.relative) == pytest.approx(
            (*a.absolute, a.se, a.p_value, *a.relative), abs=1e-9
        )
    with pytest.raises(lift.DataProblem):
        experiment.cupac(summary, metric="m", features=["x"])


def test_balance():
    df = sample()
    df.x += df.v
    t = lift.Trial(df, "v", 0, (lift.Mean("m", "y", ("x",)),))
    for e in (experiment.cuped(t, metric="m"), experiment.cupac(t, metric="m", features=["x"])):
        assert any(c.critical and c.status == "fail" for c in e.checks)
        assert e.claim == lift.Claim.ASSOCIATION


def test_out_of_fold():
    class Guard:
        def fit(self, x, y):
            self.ids = set(x[:, 0])

        def predict(self, x):
            assert self.ids.isdisjoint(x[:, 0])
            return x[:, 0] ** 2

    t = lift.Trial(sample(), "v", 0, (lift.Mean("m", "y"),))
    experiment.cupac(t, metric="m", features=["x"], model=Guard())
    e = experiment.cupac(t, metric="m", features=["x"], seed=42)
    assert same(lift.rerun(e, t), e)


def test_multivariate_ratio():
    df = sample()
    t = lift.Trial(df, "v", 0, (lift.Ratio("m", "y", "d", ("x", "z")),))
    e = experiment.cuped(t, metric="m")
    x = df[["x", "z"]].to_numpy()
    y = (df.y - df.d * df.y.sum() / df.d.sum()) / df.d.mean()
    beta = np.linalg.lstsq(x - x.mean(0), y - y.mean(), rcond=None)[0]
    estimates = []
    variances = []
    for _, group in df.groupby("v"):
        r = group.y.sum() / group.d.sum()
        adj = (group[["x", "z"]].to_numpy() - x.mean(0)) @ beta
        estimates.append(r - adj.mean())
        variances.append(((group.y - group.d * r) / group.d.mean() - adj).var() / len(group))
    assert e.absolute.value == pytest.approx(estimates[1] - estimates[0], abs=1e-9)
    assert e.se == pytest.approx(np.sqrt(sum(variances)), abs=1e-9)


def test_fixed_weights():
    d = pd.DataFrame(
        {
            "v": [0, 0, 1, 1, 1, 1, 0, 0, 1, 1],
            "s": [0] * 6 + [1] * 4,
            "y": [0, 2, 1, 3, 1, 3, 10, 12, 14, 16],
        }
    )
    t = lift.Trial(d, "v", 0, (lift.Mean("m", "y"),), strata="s")
    e = experiment.stratified(t, metric="m")
    assert e.absolute.value == pytest.approx(0.6 + 4 * 0.4)
    assert e.se**2 == pytest.approx(0.6**2 * (1 + 1 / 3) + 0.4**2 * 2)


def test_weak_balance():
    t = lift.Trial(sample(), "v", 0, (lift.Mean("m", "y", ("x",)),))
    checks = experiment.cuped(t, metric="m").checks
    assert any(c.id == "design.srm" for c in checks)
    check = next(c for c in checks if c.id == "experiment.balance")
    assert check.status == "warn" and check.params["weak"]
    assert check.text("en") != check.text("ru")
