from typing import Any

import prodlift as pl
from prodlift.rdd import density


def test_density_senate(golden: Any) -> None:
    data = pl.data.load("senate")[["margin"]].dropna().assign(y=0.0)
    t = density(pl.CrossSection(data, "y", running="margin")).statistic
    print("senate t", t)
    assert (
        t is not None and abs(t) < 1.5 and t * golden("rd_iv.rddensity_senate")["t_jackknife"] > 0
    )
