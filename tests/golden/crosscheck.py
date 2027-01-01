from collections.abc import Callable
from typing import Any

import pytest

from tools.crosscheck_report import comparisons


@pytest.mark.slow
def test_crosscheck(golden: Callable[[str], Any]) -> None:
    rows = comparisons()
    expected = {
        ("mpdta", "pyfixest"): golden("did_mpdta.twfe")[0],
        ("castle", "diff-diff"): golden("did_castle.cohort_first_post_year.cs_never_dr")[0],
        ("prop99", "pysyncon"): golden("synth.sc_outcomes_only.att"),
        ("nhefs_complete", "linearmodels"): golden("observational.nhefs.g_formula_ate"),
        ("sipp1991", "DoubleML"): golden("dml.plr")[0],
    }
    print(rows.to_string(index=False))
    for (name, package), target in expected.items():
        row = rows.set_index(["dataset", "package"]).loc[name, package]
        expected_value = (
            pytest.approx(target, abs=1e-3)
            if name == "prop99"
            else pytest.approx(target, rel=1e-6, abs=0)
        )
        assert row.estimate == expected_value
        assert row.se > 0 and row.version
        assert row.delta_se < 0.1
        assert row.prodlift == expected_value
        if name == "prop99":
            assert row.own_se is None and row.scale == row.se
        else:
            assert row.scale == row.own_se
    for package, key in [
        ("pyfixest", "did_mpdta.twfe"),
        ("diff-diff", "did_castle.cohort_first_post_year.cs_never_dr"),
        ("DoubleML", "dml.plr"),
    ]:
        assert rows.set_index("package").loc[package, "se"] == pytest.approx(
            golden(key)[1], rel=1e-6, abs=0
        )
