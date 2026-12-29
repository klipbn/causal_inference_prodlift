import numpy as np
import pandas as pd
import pytest

import prodlift as lift
from prodlift import design


def test_history():
    y = np.arange(20.0)
    m = lift.Ratio("r", "y", "d")
    t = lift.Trial(pd.DataFrame({"v": y % 2, "y": y, "d": 2.0}), "v", 0, (m,))
    opts = {"history": t, "allocation": 2.0, "r2": 0.4, "cluster_size": 5, "icc": 0.25}
    n = design.sample_size(m, 0.2, **opts)
    assert n == pytest.approx(design.sample_size(y.std(ddof=1) / 2, 0.2) * 0.75 * 0.6 * 2)
    assert design.mde(m, n, **opts) == pytest.approx(0.2)


def test_split():
    y = np.arange(100.0)
    t = lift.Trial(
        pd.DataFrame({"v": y >= 20, "y": y}),
        "v",
        False,
        (lift.Mean("m", "y"),),
        expected_split={False: 0.5, True: 0.5},
    )
    assert design.srm(t).status == "fail"
    assert lift.experiment.mean(t, metric="m").claim == "association"
    a = lift.Trial(t.aggregates(), "v", False, t.metrics, expected_split={False: 0.2, True: 0.8})
    assert design.srm(a).statistic == 1
    assert lift.experiment.mean(a, metric="m").claim == "causal"


def test_aa():
    c = np.repeat(np.arange(100), 10)
    rng = np.random.default_rng(6)
    t = lift.Trial(
        pd.DataFrame(
            {"v": c % 2, "c": c, "y": rng.normal(size=100)[c], "z": rng.normal(size=len(c))}
        ),
        "v",
        0,
        (lift.Mean("bad", "y"), lift.Mean("good", "z")),
        cluster="c",
    )
    check = design.aa(t, seed=8)
    assert check.status == "fail"
    assert check.params["failed"] == ["bad"]
    assert check == design.aa(t, seed=8)


def test_default_split_blocks_causal():
    y = np.arange(100.0)
    t = lift.Trial(pd.DataFrame({"v": y >= 20, "y": y}), "v", False, (lift.Mean("m", "y"),))
    e = lift.experiment.mean(t, metric="m")
    assert design.srm(t) in e.checks
    assert e.claim == lift.Claim.ASSOCIATION


def test_historical_variances():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    d = np.array([2.0, 1.0, 4.0, 3.0])
    mean, ratio = lift.Mean("m", "y"), lift.Ratio("r", "y", "d")
    t = lift.Trial(pd.DataFrame({"v": [0, 1, 0, 1], "y": y, "d": d}), "v", 0, (mean, ratio))
    for metric, sd in [(mean, y.std(ddof=1)), (ratio, (y - d).std(ddof=1) / d.mean())]:
        assert design.mde(metric, 200, history=t) == pytest.approx(design.mde(sd, 200))
