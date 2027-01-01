from typing import Any

import numpy as np

import prodlift as pl
from prodlift.rdd import sharp


def test_senate(golden: Any) -> None:
    ref = golden("rd_iv.rd_senate")
    data = pl.data.load("senate")[["vote", "margin"]].dropna()
    cs = pl.CrossSection(data, "vote", running="margin")
    result = sharp(cs, h=ref["h"], b=ref["b"])
    for prefix, key in [("", "n"), ("effective_", "n_eff")]:
        assert [result.n[prefix + s] for s in ("left", "right")] == ref[key]
    for name, row in result.tables["estimates"].iterrows():
        target = ref[name]
        print(name, row.tolist())
        np.testing.assert_allclose(
            row, [target["coef"], target["se"], *target["ci"]], atol=1e-5, rtol=0
        )
    assert list(result.tables["estimates"].index) == ["conventional", "bias_corrected", "robust"]
    np.testing.assert_allclose(
        [*result.absolute, result.se],
        [ref["robust"]["coef"], *ref["robust"]["ci"], ref["robust"]["se"]],
        atol=1e-5,
        rtol=0,
    )
