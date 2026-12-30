import pytest

from prodlift import CrossSection, iv
from prodlift.data import load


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
    e = method(cs, robust=robust)
    assert e.n["rows"] == ref["n"]
    mode = "HC1" if robust else "classic"
    pairs = [
        (e.meta["ols"], ref["ols"]),
        ((e.absolute.value, e.se), ref["tsls_robust" if robust else "tsls_classic"]),
        (e.meta["ar"][0], ref["anderson_rubin_ci_" + mode]),
    ]
    errors = [abs(e.meta["first_stage_f"] - ref["first_stage_F_" + mode])]
    errors.extend(abs(a - b) for x, y in pairs for a, b in zip(x, y, strict=True))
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
    assert e.absolute.value == pytest.approx(ref.params.iloc[-1], abs=1e-8)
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
    assert abs(iv.effective_f(cs).statistic - ref["first_stage_F_HC1"]) < 1e-6
    nparts = iv.anderson_rubin(cs).parts
    assert len(nparts) == 1
    assert nparts[0] == pytest.approx(ref["anderson_rubin_ci_HC1"], abs=1e-6)
