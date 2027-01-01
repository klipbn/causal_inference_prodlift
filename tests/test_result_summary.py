"""Small results retain their interpretation across language changes."""

import numpy as np
import pandas as pd
import pytest

import prodlift as lift
from prodlift.stats.linear import ols


def curve() -> lift.Curve:
    cs = lift.CrossSection(pd.DataFrame({"y": [1, 0, 0, 1], "d": [1, 0, 1, 0]}), "y", "d")
    return lift.uplift.qini(cs, [1, 0, 0, -1])


def test_curve_axes() -> None:
    c = curve()
    np.testing.assert_array_equal(c.x, [0, 1, 3, 4])
    assert c.x is c.n and c.y is c.qini
    assert c.area == c.qini_auc == 1
    assert c.auuc == c.uplift_auc


def test_small_results(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lift.options, "lang", "ru")
    x, d, y = np.random.default_rng(12).normal(size=(3, 100))
    fit = ols(y, np.column_stack([np.ones(len(d)), x, d]), vcov="classic")
    cs = lift.CrossSection(
        pd.DataFrame({"x": x, "d": (d > 0).astype(int), "y": y}), "y", "d", ("x",)
    )
    results = [
        (lift.sens.ovb(fit), "residual", "остаточ"),
        (lift.sens.evalue(1.8), "risk", "риск"),
        (lift.iv.IntervalSet(((-np.inf, -1), (2, np.inf))), "set", "множество"),
        (lift.switchback.design(8, 2, 2), "blocks", "блок"),
        (lift.geo.GeoDesign((1,), (2,), None, None, 4, 4), "region", "регион"),
        (lift.did.HonestResult(pd.DataFrame(), None), "grid", "сетк"),
        (curve(), "ranking", "ранжирован"),
        (lift.uplift.learner(cs, folds=2, repeats=1), "sample", "выборк"),
    ]
    for result, en, ru in results:
        assert result.summary() == result.summary("ru")
        assert ru in result.summary().lower()
        assert en in result.summary("en").lower()
        assert "None" not in result.summary()


def test_edges() -> None:
    assert "∅" in lift.iv.IntervalSet(()).summary("ru")
    rays = lift.iv.IntervalSet(((-np.inf, -1), (2, np.inf)))
    assert "(-∞, -1] ∪ [2, ∞)" in rays.summary("en")
    assert "0.5" in lift.did.HonestResult(pd.DataFrame(), 0.5).summary("ru")
    assert "10" in lift.geo.GeoDesign((1,), (2,), 0.1, 0.05, 4, 4).summary("en")
