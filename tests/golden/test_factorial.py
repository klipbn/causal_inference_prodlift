import pandas as pd
import pytest

import prodlift as lift
from tests.compare import same


def test_hand_contrasts():
    # Cell means 1, 3, 4, 10. ITT=5, exposure difference=1/2.
    df = pd.DataFrame(
        {
            "z": [0] * 4 + [1] * 4,
            "b": [0, 0, 1, 1] * 2,
            "y": [0, 2, 2, 4, 3, 5, 9, 11],
            "d": [0] * 6 + [1] * 2,
            "c": range(8),
        }
    )
    t = lift.Trial(df, "z", 0, (lift.Mean("m", "y"),), exposed="d", cluster="c")
    for fn, kwargs, value in [
        (lift.experiment.cluster, {}, 5),
        (lift.experiment.cace, {}, 10),
        (lift.experiment.interaction, {"other": "b"}, 4),
    ]:
        e = fn(t, metric="m", **kwargs)
        print(e.absolute.value, value)
        assert e.absolute.value == pytest.approx(value, abs=1e-9)
        assert same(lift.rerun(e, t), e)


# Generated clusters and contacts on NSW check arithmetic only.
@pytest.mark.parametrize("width", [5, 6])
def test_cluster_nsw(dataset, golden, width):
    from statsmodels.api import OLS, add_constant

    df = dataset("nsw_mixtape").astype({"re78": "float64", "treat": "int64"})
    df["group"] = 2 * (df.groupby("treat").cumcount() // width) + df.treat
    sizes = df.groupby("group").size()
    assert sizes.min() > 1 and (sizes.nunique() > 1) == (width == 6)
    trial = lift.Trial(df, "treat", 0, (lift.Mean("m", "re78"),), cluster="group")
    effect = lift.experiment.cluster(trial, metric="m")
    fit = OLS(df.re78, add_constant(df.treat)).fit(
        cov_type="cluster", cov_kwds={"groups": df.group, "use_correction": True}
    )
    means = df.groupby("treat").re78.mean()
    diff = means[1] - means[0]
    assert diff == pytest.approx(golden("experiments.mean.effect_size"), rel=1e-6, abs=0)
    assert abs(effect.absolute.value - diff) < 1e-9
    assert abs(effect.absolute.value - fit.params["treat"]) < 1e-9
    assert abs(effect.se - fit.bse["treat"]) < 1e-9
    print(width, len(sizes), diff, effect.se)


@pytest.mark.parametrize("full", [True, False])
def test_cace_nsw(dataset, golden, full):
    from linearmodels.iv import IV2SLS

    df = dataset("nsw_mixtape").astype({"re78": "float64", "treat": "int64"})
    rank = df.groupby("treat").cumcount()
    df["contact"] = df.treat if full else (rank % 5 <= 2 * df.treat).astype(int)
    trial = lift.Trial(df, "treat", 0, (lift.Mean("m", "re78"),), exposed="contact")
    effect = lift.experiment.cace(trial, metric="m")
    itt = golden("experiments.mean.effect_size")
    rates = df.groupby("treat").contact.mean()
    assert tuple(rates) == ((0, 1) if full else (0.2, 0.6))
    first = rates[1] - rates[0]
    assert effect.meta["itt"] == pytest.approx(itt, rel=1e-6, abs=0)
    assert abs(effect.meta["first_stage"] - first) < 1e-12
    beta = itt / first
    assert abs(effect.absolute.value - beta) < 1e-9
    if not full:
        fit = IV2SLS.from_formula("re78 ~ 1 + [contact ~ treat]", df).fit()
        assert abs(effect.absolute.value - fit.params["contact"]) < 1e-9
    variance = sum(
        (arm.re78.var() + beta**2 * arm.contact.var() - 2 * beta * arm.re78.cov(arm.contact))
        / len(arm)
        for _, arm in df.groupby("treat")
    )
    assert abs(effect.se - variance**0.5 / first) < 1e-9
    print(full, itt, first, beta, effect.se)


def test_cluster_ratio_wls():
    import numpy as np
    from statsmodels.api import WLS, add_constant

    c = np.repeat(np.arange(50), 2 + np.arange(50) % 7)
    z = c % 2
    d = 1 + np.arange(len(c)) % 5
    y = c // 2 + z
    df = pd.DataFrame({"c": c, "z": z, "y": y, "d": d})
    t = lift.Trial(df, "z", 0, (lift.Ratio("m", "y", "d"),), cluster="c")
    fit = WLS(y / d, add_constant(z), weights=d).fit(
        cov_type="cluster", cov_kwds={"groups": c}, use_t=True
    )
    e = lift.experiment.ratio(t, metric="m")
    assert abs(e.absolute.value - fit.params[1]) < 1e-9
    assert abs(e.se - fit.bse[1]) < 1e-9
    assert abs(e.p_value - fit.pvalues[1]) < 1e-9
    print(e.absolute.value, e.se, e.p_value)


def test_cluster_ratio_nsw(dataset, golden):
    from statsmodels.api import WLS, add_constant

    df = dataset("nsw_mixtape").astype({"re78": "float64", "educ": "float64", "treat": "int64"})
    df["group"] = 2 * (df.groupby("treat").cumcount() // 6) + df.treat
    trial = lift.Trial(df, "treat", 0, (lift.Ratio("r", "re78", "educ"),), cluster="group")
    effect = lift.experiment.cluster(trial, metric="r")
    fit = WLS(df.re78 / df.educ, add_constant(df.treat), weights=df.educ).fit(
        cov_type="cluster", cov_kwds={"groups": df.group, "use_correction": True}, use_t=True
    )
    assert effect.absolute.value == pytest.approx(
        golden("experiments.ratio.effect_size"), rel=1e-6, abs=0
    )
    assert abs(effect.absolute.value - fit.params["treat"]) < 1e-9
    assert abs(effect.se - fit.bse["treat"]) < 1e-9
    assert abs(effect.p_value - fit.pvalues["treat"]) < 1e-9
    print(effect.absolute.value, effect.se, fit.bse["treat"])
    assert effect.method == "experiment.cluster"
