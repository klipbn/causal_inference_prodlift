import pytest

from prodlift import CrossSection, Effect, iv, rerun
from prodlift.data import load
from tests.compare import same


@pytest.mark.parametrize("method", [iv.tsls, iv.liml])
@pytest.mark.parametrize("robust", [False, True])
def test_card(golden, method, robust):
    ref = golden("rd_iv.card")
    cs = CrossSection(
        load("close_college").dropna(),
        "lwage",
        "educ",
        tuple(ref["controls"].split(" + ")),
        ("nearc4",),
    )
    # Card uses the pre-deletion sample size for the F quantile only.
    f_df = None if robust else len(load("close_college")) - len(cs.covariates) - 2
    e = method(cs, robust=robust, f_df=f_df)
    assert same(rerun(Effect.from_json(e.to_json()), cs).meta["ar"], e.meta["ar"])
    if not robust:
        assert method(cs, robust=False).meta["ar"][0] == pytest.approx(
            _classic_bounds(cs), rel=1e-6, abs=0
        )
    assert e.n["rows"] == ref["n"]
    mode = "HC1" if robust else "classic"
    ar_ref = ref["anderson_rubin_ci_" + mode]
    assert iv.anderson_rubin(cs, robust=robust, f_df=f_df).parts[0] == pytest.approx(
        ar_ref, rel=1e-6, abs=0
    )
    pairs = [
        (e.meta["ols"], ref["ols"]),
        ((e.absolute.value, e.se), ref["tsls_robust" if robust else "tsls_classic"]),
        (e.meta["ar"][0], ar_ref),
    ]
    pairs.append(([e.meta["first_stage_f"]], [ref["first_stage_F_" + mode]]))
    errors = [abs(a / b - 1) for x, y in pairs for a, b in zip(x, y, strict=True)]
    print(method.__name__, mode, max(errors))
    assert max(errors) < 1e-6


def test_liml_reference():
    import numpy as np
    import pandas as pd
    from linearmodels.iv import IVLIML

    z, w, u, v = np.random.default_rng(21).normal(size=(4, 500))
    d = z + w + u
    y = d + u + v
    cs = CrossSection(
        pd.DataFrame({"z": z, "w": w, "d": d, "y": y}), "y", "d", instruments=("z", "w")
    )
    ref = IVLIML(y, np.ones(len(y)), d, np.column_stack((z, w))).fit()
    e = iv.liml(cs)
    expected = ref.params.iloc[-1]
    print(e.absolute.value, expected)
    assert e.absolute.value == pytest.approx(expected, abs=1e-8)
    assert e.meta["sargan_p"] == pytest.approx(ref.sargan.pval, abs=1e-8)


def test_diagnostics_card(golden):
    ref = golden("rd_iv.card")
    cs = CrossSection(
        load("close_college").dropna(),
        "lwage",
        "educ",
        tuple(ref["controls"].split(" + ")),
        ("nearc4",),
    )
    assert abs(iv.effective_f(cs).statistic / ref["first_stage_F_HC1"] - 1) < 1e-6
    nparts = iv.anderson_rubin(cs).parts
    print(nparts)
    assert len(nparts) == 1
    assert nparts[0] == pytest.approx(ref["anderson_rubin_ci_HC1"], rel=1e-6, abs=0)


def _classic_bounds(cs):
    import statsmodels.api as sm
    from scipy.optimize import brentq
    from scipy.stats import f

    x = sm.add_constant(cs.data[["nearc4", *cs.covariates]])

    def gap(beta):
        fit = sm.OLS(cs.data.lwage - beta * cs.data.educ, x).fit()
        return fit.tvalues["nearc4"] ** 2 - f.ppf(0.95, 1, fit.df_resid)

    return brentq(gap, -1, 0.1), brentq(gap, 0.1, 1)
