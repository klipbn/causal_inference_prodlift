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
    r = lift.did.honest(e, "smoothness", m=(0,), horizon=1)
    assert (r.table.low + r.table.high).item() == pytest.approx(4)
    assert r.breakdown is None
    e.meta["base"] = "varying"
    with pytest.raises(DataProblem, match="universal"):
        lift.did.honest(e)
