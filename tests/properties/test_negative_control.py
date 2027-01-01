import numpy as np
import pandas as pd
import pytest

import prodlift as lift


def test_control_sign_and_null():
    rng = np.random.default_rng(46)
    x, y, z = rng.normal(size=(3, 800))
    d = np.arange(800) % 2
    df = pd.DataFrame(
        {"x": x, "y": y, "z": z, "d": d, "positive": z + 2 * d, "negative": z - 2 * d}
    )
    cs = lift.CrossSection(df, "y", "d", ("x",))
    checks = [
        lift.obs.negative_control(cs, k, estimator="obs.regression", pooled=True)
        for k in ("z", "positive", "negative")
    ]
    assert [c.status for c in checks] == ["warn", "fail", "fail"]
    assert checks[1].statistic - checks[2].statistic == pytest.approx(4)
    with pytest.raises(lift.DataProblem):
        lift.obs.negative_control(cs, "y")
