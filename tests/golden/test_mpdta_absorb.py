from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest

from prodlift.stats.demean import absorb


def test_mpdta_twfe(dataset: Callable[[str], pd.DataFrame], golden: Callable[[str], float]) -> None:
    d = dataset("mpdta")
    treated = (d["first.treat"] > 0) & (d.year >= d["first.treat"])
    x, y = absorb(np.column_stack((treated, d.lemp)), (d.countyreal, d.year)).T
    print(x @ y / (x @ x))
    assert x @ y / (x @ x) == pytest.approx(golden("did_mpdta.twfe_cr1.beta"), abs=1e-8)


def test_mpdta_untreated_singletons(dataset: Callable[[str], pd.DataFrame]) -> None:
    d = dataset("mpdta")
    pre = d[(d["first.treat"] == 0) | (d.year < d["first.treat"])]
    residual = absorb(pre.lemp, (pre.countyreal, pre.year))
    singleton = ~pre.countyreal.duplicated(keep=False)
    assert len(residual) == len(pre) == 2209
    expected = 20
    print(singleton.sum(), expected)
    assert singleton.sum() == expected
    assert (pre.loc[singleton, "first.treat"] == 2004).all()
    np.testing.assert_allclose(residual[singleton], 0, atol=1e-12)
