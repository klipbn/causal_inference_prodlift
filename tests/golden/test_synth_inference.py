from collections.abc import Callable
from typing import Any

import numpy as np

import prodlift as lift


def test_prop99(golden: Callable[[str], Any]) -> None:
    df = lift.data.load("prop99")
    df["g"] = np.where(df.State == "California", 1989, 0)
    panel = lift.Panel(df, "State", "Year", "PacksPerCapita", cohort="g")
    ref = golden("synth.placebo_in_space")
    r = lift.synth.sc(panel)
    ratio = r.tables["placebo"].rmspe_ratio
    assert abs(ratio.iloc[0] - ref["rmspe_ratio"]) < 0.001
    assert (ratio >= ratio.iloc[0]).sum() == ref["rank"] == 3
    assert len(ratio) == ref["units"] == 39 and r.p_value == ref["p"]
    for theta in (0, -20):
        shifted = df.copy()
        shifted.loc[(df.g > 0) & (df.Year >= 1989), "PacksPerCapita"] -= theta
        r = lift.synth.sc(
            lift.Panel(shifted, "State", "Year", "PacksPerCapita", cohort="g"),
            inference="conformal",
        )
        print(theta, r.p_value, r.absolute)
        assert r.p_value == golden(f"synth.conformal_moving_block.p_theta_{theta}")
        assert (r.absolute.low <= 0 <= r.absolute.high) == (r.p_value > 0.05)
