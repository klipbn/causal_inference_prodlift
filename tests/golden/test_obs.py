import pandas as pd
import pytest

from prodlift import CrossSection, obs
from prodlift.data import load


def test_nhefs(golden):
    df = load("nhefs_complete")
    x = pd.get_dummies(
        df[
            [
                "sex",
                "race",
                "age",
                "education",
                "smokeintensity",
                "smokeyrs",
                "exercise",
                "active",
                "wt71",
            ]
        ],
        columns=["sex", "race", "education", "exercise", "active"],
        drop_first=True,
        dtype=float,
    )
    for name in ("age", "smokeintensity", "smokeyrs", "wt71"):
        x[name + "2"] = df[name] ** 2
    cs = CrossSection(pd.concat([df[["wt82_71", "qsmk"]], x], axis=1), "wt82_71", "qsmk", tuple(x))
    for key, e in [
        ("g_formula_ate", obs.regression(cs)),
        ("ipw_hajek_ate", obs.ipw(cs)),
        ("overlap_weights_ato", obs.ipw(cs, "ATO")),
    ]:
        error = abs(e.absolute.value - golden("observational.nhefs." + key))
        print(key, e.absolute.value, error)
        assert error < 1e-6


@pytest.mark.parametrize("key", ["cps_ols", "experiment_regression_adjusted"])
def test_nsw(key, golden):
    df = load("nsw_mixtape")
    if key == "cps_ols":
        df = pd.concat([df[df.treat == 1], load("cps_mixtape")], ignore_index=True)
    df = df.assign(age2=df.age**2, educ2=df.educ**2)
    cs = CrossSection(
        df,
        "re78",
        "treat",
        ("age", "age2", "educ", "educ2", "marr", "nodegree", "black", "hisp", "re74", "re75"),
    )
    value = obs.regression(cs, pooled=True).absolute.value
    error = abs(value - golden("observational.nsw." + key))
    print(key, value, error)
    assert error < 1e-6
