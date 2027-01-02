from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import prodlift as pl
from tests.compare import same


@pytest.mark.parametrize("key", ["plr", "irm_ate"])
def test_dml(golden: Callable[[str], Any], key: str) -> None:
    ref = golden("dml")
    df = pl.data.load("sipp1991")
    assert len(df) == ref["n"]
    folds = np.arange(len(df)) % 5
    results = []
    for dtype in ("float64", "float32"):
        cs = pl.CrossSection(df.astype(dtype), "net_tfa", "e401", tuple(ref["covariates"]))
        if key == "plr":
            e = pl.obs.dml_plr(cs, LinearRegression(), LinearRegression(), folds=folds)
        else:
            logit = make_pipeline(
                StandardScaler(), LogisticRegression(C=1e6, max_iter=5000, tol=1e-10)
            )
            e = pl.obs.dml_irm(cs, LinearRegression(), logit, folds=folds)
        results.append((e.absolute.value, e.se))
        print(key, dtype, results[-1])
        assert results[-1] == pytest.approx(ref[key], abs=1e-4)
        if key == "irm_ate":
            assert any(c.id == "dml.influence" and c.status == "warn" for c in e.checks)
    assert same(results[0], results[1])
