from typing import Any

import pytest

import prodlift as pl
from prodlift import rdd


def test_senate_bandwidth(golden: Any) -> None:
    ref = golden("rd_iv.rd_senate")
    data = pl.data.load("senate")[["vote", "margin"]].dropna()
    cs = pl.CrossSection(data, "vote", running="margin")
    table = rdd.sharp(cs).tables["bandwidth"]
    print(table)
    assert table.loc[1, "h"] == pytest.approx(ref["h"], rel=0.1)
    assert table.loc[1, "pilot_b"] == pytest.approx(ref["b"], rel=0.1)
