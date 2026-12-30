from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

import prodlift as lift

Reference = Callable[[str], Any]


def mpdta(cov: bool) -> lift.Panel:
    return lift.Panel(
        lift.data.load("mpdta"),
        "countyreal",
        "year",
        "lemp",
        cohort="first.treat",
        covariates=("lpop",) if cov else (),
    )


def test_r_cells(golden: Reference) -> None:
    rows = golden("did_mpdta.r_did_attgt")
    assert len(rows) == 48
    for scenario in ("nev_dr", "nyt_dr", "nev_ipw", "nev_reg_cov"):
        control, method, *cov = scenario.split("_")
        result = lift.did.att_gt(
            mpdta(bool(cov)), control="never" if control == "nev" else "not_yet", method=method
        )
        cells = result.tables["group_time"].set_index(["group", "t"])
        expected = {
            (r["group"], r["t"]): [r["att"], r["se"]]
            for r in rows
            if r["scenario"] == "mpdta_" + scenario
        }
        print(scenario, cells[["att", "se"]].to_dict("index"))
        assert len(cells) == len(expected) == 12
        for key, pair in expected.items():
            np.testing.assert_allclose(
                cells.loc[key, ["att", "se"]].to_numpy(float), pair, rtol=1e-6, atol=0
            )


@pytest.mark.parametrize("method", ["dr", "ipw"])
def test_lpop(method: str, golden: Reference) -> None:
    e = lift.did.att_gt(mpdta(True), control="never", method=method)
    print(e.absolute.value, e.se)
    np.testing.assert_allclose(
        [e.absolute.value, e.se], golden(f"did_mpdta.cs_never_{method}_lpop"), rtol=1e-6, atol=0
    )


@pytest.mark.parametrize(("label", "shift"), [("first_post_year", 0), ("one_year_earlier", -1)])
def test_castle(label: str, shift: int, golden: Reference) -> None:
    d = lift.data.load("castle")
    d["y"] = np.log(d.homicide)
    d["g"] = d.sid.map(d[d.post > 0].groupby("sid").year.min()) + shift
    e = lift.did.att_gt(lift.Panel(d, "sid", "year", "y", cohort="g"), control="never")
    print(e.absolute.value, e.se)
    np.testing.assert_allclose(
        [e.absolute.value, e.se],
        golden(f"did_castle.cohort_{label}.cs_never_dr"),
        rtol=1e-6,
        atol=0,
    )
