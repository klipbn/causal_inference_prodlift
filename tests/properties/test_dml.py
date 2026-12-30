import numpy as np
import pandas as pd
import pytest

import prodlift as pl


@pytest.mark.parametrize("name", ["dml_plr", "dml_irm"])
def test_repeated_scores(name: str) -> None:
    rng = np.random.default_rng(8)
    x = rng.normal(size=200)
    d = rng.binomial(1, 0.5, len(x)) if name == "dml_irm" else x + rng.normal(size=len(x))
    df = pd.DataFrame({"x": x, "d": d, "y": 2 * d + x + rng.normal(size=len(x))})
    fit = getattr(pl.obs, name)
    cs = pl.CrossSection(df, "y", "d", ("x",))
    e = fit(cs, folds=3, repeats=5, seed=9)
    t = e.tables["splits"]
    assert len(t) == 5 and t.estimate.nunique() == 5
    assert e.absolute.value == t.estimate.median()
    assert e.se == pytest.approx(np.sqrt(np.median(t.se**2 + (t.estimate - e.absolute.value) ** 2)))
    assert (t[["outcome_rmse", "treatment_rmse"]] > 0).all().all()
    rerun = pl.rerun(e, cs)
    assert rerun.absolute == e.absolute
    if name == "dml_irm":
        assert rerun.tables["splits"].to_numpy().tobytes() == t.to_numpy().tobytes()
    assert abs(e.absolute.value - 2) < 3 * e.se
    with pytest.raises(pl.DataProblem):
        fit(cs, folds=[1, 2])


def test_split_warning() -> None:
    rng = np.random.default_rng(5)
    x = rng.normal(size=40)
    d = rng.binomial(1, 0.5, len(x))
    df = pd.DataFrame({"x": x, "d": d, "y": x + rng.normal(size=len(x))})
    e = pl.obs.dml_irm(pl.CrossSection(df, "y", "d", ("x",)), folds=2, repeats=10)
    assert np.ptp(e.tables["splits"].estimate) > e.se
    check = next(c for c in e.checks if c.id == "dml.split")
    assert check.status == "warn" and check.text("ru") != check.text("en")


@pytest.mark.parametrize("width", [1, 7])
def test_nuisance_layout(width: int) -> None:
    from prodlift.stats.linear import Ridge
    from prodlift.stats.logit import Logit

    rng = np.random.default_rng(8)
    x = rng.normal(size=(199, width))
    d = rng.binomial(1, 0.5, len(x))
    y = 2 * d + x[:, 0] + rng.normal(size=len(x))
    ridge = Ridge().fit(x, y)
    logit = Logit().fit(x, d)
    for offset in range(8):
        buffer = np.empty(x.size + 7)
        shifted = buffer[offset : offset + x.size].reshape(x.shape)
        shifted[:] = x
        for design in (shifted, shifted.copy(order="F")):
            assert Ridge().fit(design, y).predict(design).tobytes() == ridge.predict(x).tobytes()
            assert Logit().fit(design, d).predict(design).tobytes() == logit.predict(x).tobytes()
