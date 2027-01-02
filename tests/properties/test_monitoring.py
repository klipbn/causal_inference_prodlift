import numpy as np
import pandas as pd
import pytest

import prodlift as lift
from prodlift.core.contracts import Mean, Ratio, Trial
from prodlift.core.errors import DataProblem
from prodlift.experiment import cuped, mean, ratio, sequential
from tests.compare import same


@pytest.mark.parametrize(
    "metric,base",
    [
        (Mean("m", "y"), mean),
        (Ratio("m", "y", "d"), ratio),
        (Mean("m", "y", ("x",)), cuped),
        (Ratio("m", "y", "d", ("x",)), cuped),
    ],
)
def test_running(metric, base):
    rng = np.random.default_rng(42)
    v = np.arange(1000) % 2
    x = rng.normal(size=len(v))
    data = pd.DataFrame(
        {"v": v, "x": x, "y": x + v + rng.normal(size=len(v)), "d": 1 + rng.random(len(v))}
    )
    t = Trial(data, "v", 0, (metric,))
    e = sequential(t, metric="m", planned_n=1000)
    fixed = base(t, metric="m")
    assert same([e.absolute.value, e.se], [fixed.absolute.value, fixed.se])
    assert e.absolute.low < fixed.absolute.low
    assert e.p_value is e.relative is None
    assert e.meta["can_stop"] and "stop" in e.summary("en") and "останов" in e.summary("ru")
    agg = Trial(t.aggregates(), "v", 0, (metric,))
    assert lift.rerun(e, agg).absolute == pytest.approx(e.absolute, abs=1e-9, rel=0)


def test_group():
    t = Trial(pd.DataFrame({"v": [0, 0, 1, 1], "y": [1, 2, 1, 2]}), "v", 0, (Mean("m", "y"),))
    e = sequential(t, metric="m", spending="pocock", look=2, looks=5)
    assert e.absolute.high == pytest.approx(2.42681 * e.se, abs=1e-4)
    assert not e.meta["can_stop"] and "continue" in e.summary("en").lower()
    for kwargs in [
        {"planned_n": 0},
        {"spending": "pocock", "look": 6, "looks": 5},
        {"spending": "bad", "look": 1, "looks": 2},
    ]:
        with pytest.raises(DataProblem):
            sequential(t, metric="m", **kwargs)
