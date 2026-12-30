from collections.abc import Callable

import numpy as np
import pytest

import prodlift as lift


@pytest.mark.parametrize("shift", [None, 0, -1])
@pytest.mark.parametrize(("se", "ref"), [("bjs", "imputation_bjs"), ("gmm", "two_stage_gardner")])
def test_imputation(golden: Callable[[str], object], shift: int | None, se: str, ref: str) -> None:
    if shift is None:
        panel = lift.Panel(
            lift.data.load("mpdta"), "countyreal", "year", "lemp", cohort="first.treat"
        )
        key = "did_mpdta"
    else:
        d = lift.data.load("castle")
        d["y"] = np.log(d.homicide)
        d["g"] = d.sid.map(d[d.post > 0].groupby("sid").year.min()) + shift
        panel = lift.Panel(d, "sid", "year", "y", cohort="g")
        key = "did_castle.cohort_" + ("one_year_earlier" if shift else "first_post_year")
    e = lift.did.imputation(panel, se=se)
    print(e.absolute.value, e.se)
    np.testing.assert_allclose([e.absolute.value, e.se], golden(f"{key}.{ref}"), rtol=1e-6, atol=0)
