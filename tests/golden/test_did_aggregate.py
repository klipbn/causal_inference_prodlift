from collections.abc import Callable
from typing import Any

import numpy as np

import prodlift as lift


def test_r_aggregates(golden: Callable[[str], Any]) -> None:
    rows = golden("did_mpdta.r_did_aggte")
    checked = 0
    for scenario in ("nev_dr", "nyt_dr", "nev_ipw", "nev_reg_cov"):
        control, method, *cov = scenario.split("_")
        panel = lift.Panel(
            lift.data.load("mpdta"),
            "countyreal",
            "year",
            "lemp",
            cohort="first.treat",
            covariates=("lpop",) if cov else (),
        )
        for kind in ("simple", "group", "event", "calendar"):
            result = lift.did.att_gt(
                panel,
                control="never" if control == "nev" else "not_yet",
                method=method,
                aggregate=kind,
            )
            expected = [
                r
                for r in rows
                if r["scenario"] == "mpdta_" + scenario
                and r["type"] == ("dynamic" if kind == "event" else kind)
            ]
            print(scenario, kind, result.absolute.value, result.se)
            assert len(expected) == (1 if kind == "simple" else len(result.tables[kind]))
            for r in expected:
                np.testing.assert_allclose(
                    [result.absolute.value, result.se],
                    [r["overall_att"], r["overall_se"]],
                    rtol=1e-6,
                    atol=0,
                )
                if kind != "simple":
                    row = result.tables[kind].set_index(kind).loc[r["egt"]]
                    np.testing.assert_allclose(
                        [row.att, row.se], [r["att_egt"], r["se_egt"]], rtol=1e-6, atol=0
                    )
                checked += 1
    assert checked == len(rows) == 60
