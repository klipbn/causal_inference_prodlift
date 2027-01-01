import numpy as np
import pandas as pd
import pytest

import prodlift as lift


def panel(effect: float = 0) -> lift.Panel:
    i, t = np.indices((11, 30))
    y = np.random.default_rng(30).normal(size=i.shape)
    y[0, 24:] += effect
    return lift.Panel(
        pd.DataFrame(
            {"i": i.ravel(), "t": t.ravel(), "y": y.ravel(), "g": np.where(i.ravel() == 0, 24, 0)}
        ),
        "i",
        "t",
        "y",
        cohort="g",
    )


def test_resolution() -> None:
    r = lift.synth.sc(panel())
    assert r.meta["min_p_value"] == 1 / 11
    assert "p < 0.05" in r.summary("en") and "p < 0,05" in r.summary("ru")
    r = lift.synth.sc(panel(100), inference="placebo_time")
    assert r.p_value == 1 / 19
    assert len(r.tables["placebo"]) == 19


@pytest.mark.parametrize("mode", ["time_split", "ttest", "conformal"])
def test_shift(mode: str) -> None:
    a, b = [lift.synth.sc(panel(x), inference=mode) for x in (0, 100)]
    np.testing.assert_allclose(np.array(a.absolute) + 100, b.absolute, atol=1e-6)
    assert b.absolute.low > 0 and b.p_value < 0.05
    assert b.observed - b.counterfactual == pytest.approx(b.absolute.value)


def test_fold_and_split_scales() -> None:
    p = panel()
    r = lift.synth.sc(p, inference="ttest")
    effects = r.tables["folds"].att
    assert r.absolute.value == pytest.approx(effects.mean())
    assert r.se == pytest.approx(effects.std() * np.sqrt(4 / 3))
    r = lift.synth.sc(p, inference="time_split", ar_bound=0)
    gap = r.tables["path"].gap.to_numpy()
    assert gap[12:24].sum() == pytest.approx(0)
    assert gap[12:24] @ np.arange(12) == pytest.approx(0)
    assert r.se == pytest.approx(
        np.linalg.norm(gap[12:24]) / np.sqrt(10) * np.sqrt(1 / 6 + 1 / 12 + 81 / 143)
    )
    assert r.absolute.high - r.absolute.value == pytest.approx(2.228138852 * r.se)


def test_held_out_history_does_not_select_weights() -> None:
    p = panel()
    a = lift.synth.sc(p, inference="time_split")
    df = p.data.copy()
    df.loc[(df.i == 0) & df.t.between(12, 23), "y"] += 10
    b = lift.synth.sc(lift.Panel(df, "i", "t", "y", cohort="g"), inference="time_split")
    pd.testing.assert_frame_equal(a.tables["weights"], b.tables["weights"])
    assert b.absolute.value == pytest.approx(a.absolute.value - 10)
    assert b.se == pytest.approx(a.se)


@pytest.mark.parametrize("shift", [0.0, 3.12345])
@pytest.mark.parametrize("end", [0.0, 2.0])
def test_narrow_conformal_acceptance(shift: float, end: float) -> None:
    i, t = np.indices((3, 25))
    y = np.array([[0.01] * 20 + [0, 9, 9, 9, end], [0.0] * 25, [-0.01] * 25])
    y[0, 20:] += shift
    df = pd.DataFrame(
        {"i": i.ravel(), "t": t.ravel(), "y": y.ravel(), "g": np.where(i.ravel() == 0, 20, 0)}
    )
    r = lift.synth.sc(lift.Panel(df, "i", "t", "y", cohort="g"), inference="conformal")
    # Only the two neighboring windows can beat the post block, replacing
    # one endpoint by a pre residual of 0.01. The optimal donor is zero here.
    assert r.absolute.low == pytest.approx(shift - 0.01, abs=1e-6)
    assert r.absolute.high == pytest.approx(shift + end + 0.01, abs=1e-6)
    assert r.p_value == ((3 if end == 0 else 2) / 25 if shift == 0 else 1 / 25)


@pytest.mark.parametrize("mode", ["placebo_time", "placebo", "conformal"])
@pytest.mark.parametrize("scale", [1e-12, 1e12])
def test_prop99_units(mode: str, scale: float) -> None:
    df = lift.data.load("prop99")
    df["g"] = np.where(df.State == "California", 1989, 0)

    def estimate(multiplier: float) -> lift.Effect:
        data = df.assign(y=df.PacksPerCapita * multiplier)
        return lift.synth.sc(lift.Panel(data, "State", "Year", "y", cohort="g"), inference=mode)

    base, scaled = estimate(1), estimate(scale)
    np.testing.assert_allclose(
        scaled.tables["weights"].weight, base.tables["weights"].weight, atol=1e-12
    )
    if mode == "placebo_time":
        assert base.p_value == 1 / 8
        np.testing.assert_allclose(
            scaled.tables["placebo"].absolute_gap / scale, base.tables["placebo"].absolute_gap
        )
    elif mode == "placebo":
        np.testing.assert_allclose(
            scaled.tables["placebo"].rmspe_ratio, base.tables["placebo"].rmspe_ratio
        )
    else:
        np.testing.assert_allclose(np.array(scaled.absolute) / scale, base.absolute)
    assert scaled.p_value == base.p_value
