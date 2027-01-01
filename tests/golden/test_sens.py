from typing import Any

import numpy as np
import pandas as pd
import pytest

import prodlift as pl
from prodlift.sens import evalue, ovb
from prodlift.stats.linear import ols


def test_darfur(golden: Any) -> None:
    d = pl.data.load("darfur")
    x = pd.get_dummies(
        d[["age", "farmer_dar", "herder_dar", "pastvoted", "hhsize_darfur", "female", "village"]],
        columns=["village"],
        drop_first=True,
    ).astype(float)
    x["constant"] = 1
    x["directlyharmed"] = d.directlyharmed
    fit = ols(d.peacefactor, x, names=list(x))
    r = ovb(fit, "female")
    ref = golden("sensitivity")
    a = ref["darfur"]
    result = [r.estimate, r.se, r.rv, r.rv_alpha, r.partial_r2]
    target = [a[key] for key in ("estimate", "se", "rv_q", "rv_qa", "r2yd_x")]
    b = pd.DataFrame(ref["darfur_bounds_female"])
    print(result, "max error", np.max(abs(r.bounds[b.columns].values - b.values)))
    np.testing.assert_allclose(result, target, rtol=1e-6)
    np.testing.assert_allclose(r.bounds[b.columns], b, rtol=1e-6)
    assert "female" in r.message


def test_evalue(golden: Any) -> None:
    r = evalue(pl.Interval(3.9, 1.8, 5))
    print(r)
    a = golden("sensitivity.evalue")
    assert [r.point, r.limit] == pytest.approx([a["rr_3.9"], a["ci_lower_1.8"]], rel=1e-6)
