from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

import prodlift as pl


def test_geo_prop99(golden: Callable[[str], Any]) -> None:
    df = pl.data.load("prop99")
    df["g"] = np.where(df.State == "California", 1989, 0)
    p = pl.Panel(df, "State", "Year", "PacksPerCapita", cohort="g")
    e = pl.geo.lift(p, spend=24)
    ref = golden("synth.sdid")["att"]
    print("SDID", e.absolute.value, ref, "ratio", e.iroas)
    assert e.absolute.value == pytest.approx(ref, abs=0.005)
    assert e.iroas.value == pytest.approx(ref / 2, abs=0.0025)
