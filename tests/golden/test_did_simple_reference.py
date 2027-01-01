from collections.abc import Callable
from typing import Any

import numpy as np

import prodlift as lift


def test_mpdta_pair(golden: Callable[[str], Any]) -> None:
    d = lift.data.load("mpdta")
    sub = d[d.year.isin([2005, 2006]) & d["first.treat"].isin([0, 2006])]
    for method, cov in [("dr", ()), ("reg", ("lpop",)), ("dr", ("lpop",)), ("ipw", ("lpop",))]:
        full, small = [
            lift.Panel(frame, "countyreal", "year", "lemp", cohort="first.treat", covariates=cov)
            for frame in (d, sub)
        ]
        cell = (
            lift.did.att_gt(full, control="never", method=method)
            .tables["group_time"]
            .set_index(["group", "t"])
            .loc[(2006, 2006)]
        )
        e = lift.did.two_by_two(small, method=method)
        print(method, cov, e.absolute.value, e.se)
        np.testing.assert_allclose([e.absolute.value, e.se], [cell.att, cell.se], rtol=1e-6, atol=0)
        if method == "reg" or not cov:
            scenario = "mpdta_nev_reg_cov" if cov else "mpdta_nev_dr"
            ref = next(
                r
                for r in golden("did_mpdta.r_did_attgt")
                if (r["scenario"], r["group"], r["t"]) == (scenario, 2006, 2006)
            )
            np.testing.assert_allclose(
                [e.absolute.value, e.se], [ref["att"], ref["se"]], rtol=1e-6, atol=0
            )
