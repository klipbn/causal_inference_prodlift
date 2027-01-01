import numpy as np
import pandas as pd
import pytest

import prodlift as lift
from prodlift.core.effect import Effect, Interval
from prodlift.core.errors import DataProblem


def test_linear_drift() -> None:
    path = pd.DataFrame({"event": [-2, 0, 1], "att": [-1, 3, 4]})
    e = Effect(
        "did.twfe",
        "y",
        "ATT",
        Interval(2, 1, 3),
        tables={"event": path},
        meta={"base": "universal"},
        influence=np.eye(3) * 0.3,
    )
    r = lift.did.honest(e, kind="smoothness", m=(0,), horizon=1)
    assert (r.table.low + r.table.high).item() == pytest.approx(4)
    assert r.breakdown is None
    e.meta["base"] = "varying"
    with pytest.raises(DataProblem, match="universal"):
        lift.did.honest(e)


def test_explicit_reference_requires_zero_effect_and_covariance() -> None:
    path = pd.DataFrame({"event": [-2, -1, 0], "att": [-1, 0, 3]})
    cov = pd.DataFrame(np.diag([0.01, 0.0, 0.01]))
    e = Effect(
        "did.twfe",
        "y",
        "ATT",
        Interval(2, 1, 3),
        tables={"event": path, "event_cov": cov},
        meta={"base": "universal"},
    )
    r = lift.did.honest(e, kind="smoothness", m=(0,))
    assert (r.table.low + r.table.high).item() == pytest.approx(4)
    path.loc[1, "att"] = 1
    with pytest.raises(DataProblem):
        lift.did.honest(e)
    path.loc[1, "att"] = 0
    cov.iloc[1, 1] = 0.01
    with pytest.raises(DataProblem):
        lift.did.honest(e)
