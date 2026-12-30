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
    assert pl.rerun(e, cs).absolute == e.absolute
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
