import numpy as np
import pytest

from prodlift import Series, series


def test_series_reference(dataset, golden):
    d = dataset("prop99").pivot(index="Year", columns="State", values="PacksPerCapita")
    d["x"] = d.drop(columns="California").mean(axis=1)
    s = Series(d.reset_index(), "Year", "California", 1989, ("x",))
    ref = golden("timeseries.segmented_ols_hac2")
    table = series.its(s, hac_lags=2).tables["coefficients"]
    assert list(table.term) == ref["columns"]
    for key in ("coef", "se"):
        np.testing.assert_allclose(table[key], ref[key], atol=0, rtol=1e-6)
    ref = golden("timeseries.local_level_with_donor_mean")
    e = series.structural(s)
    print(e.absolute.value, e.tables["forecast"].se.iloc[-1], e.meta["loglike"])
    assert e.absolute.value == pytest.approx(ref["att_mean"], abs=0.01)
    assert e.tables["forecast"].se.iloc[-1] == pytest.approx(ref["forecast_se_last"], abs=0.01)
    assert e.meta["loglike"] == pytest.approx(ref["loglike"], abs=0.001)
    assert e.meta["kalman"] == pytest.approx(ref["params"], abs=0.01)
