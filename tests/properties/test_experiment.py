import numpy as np
import pandas as pd
import pytest

import prodlift as lift
from prodlift import experiment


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
    assert lift.rerun(e, trial).to_json() == e.to_json()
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
    assert result.absolute == e.absolute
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
