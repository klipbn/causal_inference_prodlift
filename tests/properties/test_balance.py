import pandas as pd
import pytest

import prodlift as lift


@pytest.mark.parametrize("name", ["entropy_balance", "cbps"])
@pytest.mark.parametrize("target", ["ATT", "ATE", "ATO"])
def test_calibration(name, target):
    method = getattr(lift.obs, name)
    df = pd.DataFrame({"x": [0, 0, 1, 0, 1, 1], "d": [0, 0, 0, 1, 1, 1], "w": [2, 1, 1, 1, 1, 2]})
    df = df.assign(y=7 * df.x + df.d * (2 + df.x), duplicate=df.x)
    cs = lift.CrossSection(df, "y", "d", ("x", "duplicate"), weight="w")
    e = method(cs, estimand=target)
    assert e.absolute.value == pytest.approx(2.75 if target == "ATT" else 2.5)
    assert e.tables["balance"].after.abs().max() < 1e-8
    assert e.claim == "association"
    with pytest.raises(lift.NotIdentified, match="x"):
        method(lift.CrossSection(df.assign(x=df.d), "y", "d", ("x",)), estimand=target)


@pytest.mark.parametrize("name", ["entropy_balance", "cbps"])
@pytest.mark.parametrize("target", ["ATT", "ATE", "ATO"])
def test_weight_derivative(name, target):
    import numpy as np

    method = getattr(lift.obs, name)
    rng = np.random.default_rng(16)
    df = pd.DataFrame({"x": rng.normal(size=60), "d": np.arange(60) % 2, "y": rng.normal(size=60)})
    df["w"] = 1.0

    def fit():
        return method(lift.CrossSection(df, "y", "d", ("x",), weight="w"), estimand=target)

    e = fit()
    for i in (0, 1):
        df.loc[i, "w"] = 1.00001
        plus = fit().absolute.value
        df.loc[i, "w"] = 0.99999
        minus = fit().absolute.value
        df.loc[i, "w"] = 1.0
        assert e.influence[i, 0] == pytest.approx((plus - minus) / 2e-5, abs=1e-8)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_entropy_att_preserves_unweighted_treated_mean(dtype):
    df = pd.DataFrame({"x": [0, 1, 0, 1, 1], "d": [0, 0, 1, 1, 1], "y": [0, 0, 10000, 1, 2]})
    df["y"] = df.y.astype(dtype)
    cs = lift.CrossSection(df, "y", "d", ("x",))
    assert cs.data.y.dtype == "float64"
    result = lift.obs.entropy_balance(cs)
    assert result.absolute.value == float(df.y.to_numpy()[2:].mean(dtype=float))


@pytest.mark.parametrize("name", ["entropy_balance", "cbps"])
def test_identical_float32_groups_have_zero_att(name: str) -> None:
    df = pd.DataFrame(
        {
            "x": [0, 1, 1] * 2000,
            "d": [0] * 3000 + [1] * 3000,
            "y": pd.Series([10000, 10000.01, 10000.02] * 2000, dtype="float32"),
        }
    )
    result = getattr(lift.obs, name)(lift.CrossSection(df, "y", "d", ("x",)), estimand="ATT")
    assert result.absolute.value == 0
    assert result.p_value == 1
