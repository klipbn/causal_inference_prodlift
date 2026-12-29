import pytest

import prodlift as pl


def test_geo_scale() -> None:
    p = pl.sim.panel(n=40, periods=12, start=8, treated=10, staggered=False).data
    a = pl.geo.lift(p, 30, "did.twfe")
    b = pl.geo.lift(p, 60, "did.twfe")
    assert a.absolute == pl.did.twfe(p).absolute
    assert a.iroas.value == pytest.approx(a.total.value / 30)
    assert [x * 2 for x in b.iroas] == pytest.approx(a.iroas)
    assert pl.rerun(a, p).iroas == a.iroas
    assert pl.Effect.from_json(a.to_json()).iroas == a.iroas
