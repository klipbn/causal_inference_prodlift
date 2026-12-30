import numpy as np
import pandas as pd
import pytest

from prodlift import CrossSection, rdd, sim


def test_full_compliance() -> None:
    cs = sim.threshold(cutoff=3).data
    sharp = rdd.sharp(cs)
    fuzzy = rdd.fuzzy(cs)
    np.testing.assert_allclose(fuzzy.absolute, sharp.absolute)
    assert fuzzy.se == pytest.approx(sharp.se)


def test_ar_inversion() -> None:
    cs = sim.threshold(fuzzy=0.95).data
    result = rdd.fuzzy(cs, h=0.6, b=0.9)
    for null in [-100, -2, 0, 1, 3, 100]:
        df = cs.data.copy()
        df["y"] -= null * df.d
        reduced = rdd.sharp(CrossSection(df, "y", running="x"), h=0.6, b=0.9)
        assert any(a <= null <= b for a, b in result.meta["ar"]) == (reduced.p_value >= 0.05)


def test_zero_jump() -> None:
    df = sim.threshold().data.data
    df["d"] = 0
    result = rdd.fuzzy(CrossSection(df, "y", "d", running="x"), h=0.5)
    assert np.isnan(result.absolute.value)
    assert result.checks[0].status == "fail"


def test_slope_units() -> None:
    x = np.linspace(-3, 3, 200)
    df = pd.DataFrame({"x": x, "y": x**2 + 3 * np.maximum(x, 0)})
    result = rdd.kink(CrossSection(df, "y", running="x"), h=2, b=3, p=1)
    assert result.absolute.value == pytest.approx(3)


def test_balance_and_exact() -> None:
    x = np.arange(-10, 11)
    df = pd.DataFrame({"x": x, "y": x >= 0, "z": (x >= 4) * 10.0})
    cs = CrossSection(df, "y", running="x", covariates=("z",))
    result = rdd.local_randomization(cs)
    assert result.n["rows"] < len(x)
    exact = rdd.local_randomization(cs, window=3)
    assert exact.p_value == pytest.approx(1 / 35)


def test_partial_compliance() -> None:
    cs = sim.threshold(n=2000, fuzzy=0.4).data
    df = cs.data.copy()
    df["y"] = 2 * df.d + df.x**2
    result = rdd.fuzzy(CrossSection(df, "y", "d", running="x"), h=0.6, b=0.9)
    assert result.absolute.value == pytest.approx(2)
    assert result.absolute.low <= 2 <= result.absolute.high
    assert 0 < result.meta["first_stage"] < 1


def test_weak_warning_first() -> None:
    cs = sim.threshold(n=2000, fuzzy=0.97, effect=2).data
    result = rdd.fuzzy(cs, h=0.5, b=0.8)
    for lang in ("en", "ru"):
        summary = result.summary(lang)
        assert summary.startswith(result.checks[0].text(lang))
        assert "Anderson-Rubin" in summary
