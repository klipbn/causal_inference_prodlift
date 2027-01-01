from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

import prodlift as lift


def test_prop99(golden: Callable[[str], Any]) -> None:
    df = lift.data.load("prop99")
    df["g"] = np.where(df.State == "California", 1989, 0)
    panel = lift.Panel(df, "State", "Year", "PacksPerCapita", cohort="g")
    ref = golden("synth.sdid")
    r = lift.synth.sdid(panel)
    print(r.absolute.value, r.se, r.p_value)
    assert r.absolute.value == pytest.approx(ref["att"], abs=0.005)
    assert r.se == pytest.approx(ref["se_placebo_all_38_donors"], abs=0.01)
    assert r.p_value == ref["rank_p_all_38_donors"]
    assert len(r.tables["placebo"]) == 38
    for table, key in (("weights", "unit"), ("time_weights", "time")):
        w = r.tables[table].set_index(key).weight
        assert len(w) == (38 if key == "unit" else 19)
        np.testing.assert_allclose(
            w, [ref[key + "_weights"].get(str(i), 0) for i in w.index], atol=0.005, rtol=0
        )
    plain = lift.synth.sdid(panel, unit_weights=False, time_weights=False)
    assert plain.absolute.value == pytest.approx(golden("synth.did_2x2"))
    with pytest.raises(lift.NotIdentified, match="Jackknife"):
        lift.synth.sdid(panel, inference="jackknife")


def test_all_231_pairs() -> None:
    p = lift.sim.panel(n=24, periods=60, start=50, treated=2, staggered=False).data
    effect = lift.synth.sdid(p, draws=200)
    expected = 231
    print(len(effect.tables["placebo"]), expected)
    assert len(effect.tables["placebo"]) == expected
    assert effect.meta["min_p_value"] == 1 / 232
