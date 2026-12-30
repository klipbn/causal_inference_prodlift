import numpy as np
import pandas as pd
import pytest

import prodlift as pl


def test_equivalence():
    rng = np.random.default_rng(7)
    s = rng.dirichlet(np.ones(8), 100)
    g = rng.normal(size=8)
    z = s @ g
    d = z + rng.normal(size=100)
    y = 2 * d + rng.normal(size=100)
    cs = pl.CrossSection(pd.DataFrame({"y": y, "d": d}), "y", "d")
    e = pl.iv.shift_share(cs, s, g)
    assert e.absolute.value == pytest.approx((z - z.mean()) @ y / ((z - z.mean()) @ d))
    assert e.meta["effective_shocks"] == pytest.approx(1 / (s.mean(0) @ s.mean(0)))
    assert e.claim == "association"
    assert pl.rerun(pl.Effect.from_json(e.to_json()), cs).se == pytest.approx(e.se)
    for bad in (-s, s[:-1], s * np.nan):
        with pytest.raises(pl.DataProblem):
            pl.iv.shift_share(cs, bad, g)
