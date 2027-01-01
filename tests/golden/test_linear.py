from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from prodlift.stats.linear import ols, tsls

Data = Callable[[str], pd.DataFrame]
Ref = Callable[[str], Any]


def test_card(dataset: Data, golden: Ref) -> None:
    d = dataset("close_college").dropna(
        subset=["educ", "lwage", "exper", "black", "south", "married", "smsa", "nearc4"]
    )
    assert len(d) == golden("rd_iv.card.n")
    x = np.c_[np.ones(len(d)), d[["exper", "black", "south", "married", "smsa"]]]
    for key, fit in [
        ("ols", ols(d.lwage, np.c_[x, d.educ], vcov="classic")),
        ("tsls_classic", tsls(d.lwage, d.educ, x, d.nearc4, vcov="classic")),
        ("tsls_robust", tsls(d.lwage, d.educ, x, d.nearc4, vcov="HC0")),
    ]:
        print(key, fit.coef[-1], fit.se[-1])
        np.testing.assert_allclose(
            [fit.coef[-1], fit.se[-1]], golden("rd_iv.card." + key), rtol=1e-6, atol=0
        )


def test_twfe(dataset: Data, golden: Ref) -> None:
    d = dataset("mpdta")
    t = d["first.treat"]
    fit = ols(
        d.lemp,
        (t > 0) & (d.year >= t),
        absorb=(d.countyreal, d.year),
        cluster=d.countyreal,
        vcov="cluster",
    )
    ref = golden("did_mpdta.twfe_cr1")
    assert fit.k == 6
    print("TWFE", fit.se)
    np.testing.assert_allclose(
        [fit.coef[0], fit.se[0]],
        [ref["beta"], ref["se_G/(G-1)*(N-1)/(N-K), K=1+T"]],
        rtol=1e-6,
        atol=0,
    )


def test_segmented(dataset: Data, golden: Ref) -> None:
    d = dataset("prop99").pivot(index="Year", columns="State", values="PacksPerCapita")
    t = np.arange(len(d))
    post = d.index >= 1989
    fit = ols(
        d.California,
        np.c_[np.ones(len(t)), t, post, np.maximum(t - (~post).sum(), 0)],
        vcov="HAC:2",
    )
    ref = golden("timeseries.segmented_ols_hac2")
    print(fit.coef, fit.se)
    np.testing.assert_allclose([fit.coef, fit.se], [ref["coef"], ref["se"]], rtol=1e-6, atol=0)
