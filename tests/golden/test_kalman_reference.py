import pytest

from prodlift.stats.kalman import fit


def test_prop99(dataset, golden):
    ref = golden("timeseries.local_level_with_donor_mean")
    m = dataset("prop99").pivot(index="Year", columns="State", values="PacksPerCapita")
    y = m["California"].to_numpy()
    x = m.drop(columns="California").mean(axis=1).to_numpy()
    pre = m.index < 1989
    model = fit(y[pre], x[pre])
    mean, se = model.forecast(int(sum(~pre)), x[~pre, None])
    att = (y[~pre] - mean).mean()
    print(model.loglike, model.params, att, se[-1])
    assert model.loglike == pytest.approx(ref["loglike"], abs=1e-3)
    for key, value in ref["params"].items():
        assert model.params[key] == pytest.approx(value, abs=1e-2)
    assert att == pytest.approx(ref["att_mean"], abs=1e-2)
    assert se[-1] == pytest.approx(ref["forecast_se_last"], abs=1e-2)
