import numpy as np
import pandas as pd
import pytest

import prodlift as lift
from prodlift import mediation
from tests.compare import same


def test_decomposition():
    rng = np.random.default_rng(82)
    x, d, u, v = rng.normal(size=(4, 800))
    d = (d > 0.25 * x).astype(int)
    m = u + x + 0.5 * d
    y = x + m * d + v
    cs = lift.CrossSection(
        pd.DataFrame({"y": y, "d": d, "m": m, "x": x}), "y", "d", ("x",), mediator="m"
    )
    direct, indirect, total = mediation.natural(cs, seed=7)
    assert abs(direct.absolute.value + indirect.absolute.value - total.absolute.value) < 1e-9
    assert same(total, lift.rerun(total, cs))
    assert same(total.absolute.value, lift.obs.aipw(cs, seed=7).absolute.value)
    for e in direct, indirect, total:
        assert e.claim == "causal_if"
        assert "mediator" in e.summary("en")
        assert "посредник" in e.summary("ru")
        assert e.se > 0
    s = direct.tables["sensitivity"]
    np.testing.assert_allclose(s.direct + s.indirect, total.absolute.value)
    assert s.direct.max() > direct.absolute.value > s.direct.min()


def test_missing_mediator():
    with pytest.raises(lift.DataProblem):
        mediation.natural(lift.CrossSection(pd.DataFrame({"y": [1, 2], "d": [0, 1]}), "y", "d"))


def test_nonlinear_outcome():
    # Exponential tilt doubles treatment odds per step. Linear regression
    # misses the quadratic, but weighting residuals recovers E[M(0)^2].
    m = np.repeat([-1, 0, 1], [200, 200, 200])
    treated = np.repeat([-1, 0, 1], [100, 200, 400])
    d = np.repeat([0, 1], [len(m), len(treated)])
    m = np.concatenate((m, treated))
    cs = lift.CrossSection(pd.DataFrame({"d": d, "m": m, "y": d * m**2}), "y", "d", mediator="m")
    direct = mediation.natural(cs, folds=1)[0]
    assert direct.absolute.value == pytest.approx(2 / 3, abs=0.005)
