from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

import prodlift as pl
from prodlift.bridge import crosscheck
from prodlift.core.errors import DataProblem, MissingExtra


def test_shift_and_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(13)
    df = pd.DataFrame(
        {"y": rng.normal(size=100), "d": np.arange(100) % 2, "x": rng.normal(size=100)}
    )
    cs = pl.CrossSection(df, "y", "d", ("x",))
    e = pl.obs.regression(cs)
    assert e.se
    shifted = replace(e, absolute=e.absolute._replace(value=e.absolute.value + e.se))
    row = crosscheck(shifted, cs).iloc[0]
    assert row.package == "linearmodels"
    assert row.estimate == pytest.approx(e.absolute.value)
    assert row.delta_se == pytest.approx(1)
    assert row.explanation
    with pytest.raises(DataProblem):
        crosscheck(replace(e, se=0), cs)
    monkeypatch.setitem(__import__("sys").modules, "linearmodels", None)
    with pytest.raises(MissingExtra, match="linearmodels"):
        crosscheck(e, cs)


def test_denominator_weights_rejected() -> None:
    i, t = np.indices((40, 5))
    df = pd.DataFrame(
        {"i": i.ravel(), "t": t.ravel(), "y": np.random.default_rng(3).normal(size=i.size)}
    )
    df["den"] = np.where(df.i % 2, 1, 10)
    df["g"] = np.where(df.i < 20, 3, 0)
    panel = pl.Panel(df, "i", "t", "y", cohort="g", denominator="den")
    effect = pl.did.twfe(panel)
    with pytest.raises(DataProblem):
        crosscheck(effect, panel)


@pytest.mark.parametrize(("left", "right"), [(False, True), (True, False), (False, False)])
def test_nondefault_plr_rejected(left: bool, right: bool) -> None:
    from sklearn.linear_model import LinearRegression

    df = pd.DataFrame(np.random.default_rng(4).normal(size=(100, 3)), columns=["x", "d", "y"])
    cs = pl.CrossSection(df, "y", "d", ("x",))
    effect = pl.obs.dml_plr(
        cs,
        LinearRegression(fit_intercept=left),
        LinearRegression(fit_intercept=right),
        folds=np.arange(len(df)) % 5,
    )
    with pytest.raises(DataProblem):
        crosscheck(effect, cs)
