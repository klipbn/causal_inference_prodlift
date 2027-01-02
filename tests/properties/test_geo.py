import pytest

import prodlift as pl
from tests.compare import same


def test_geo_scale() -> None:
    p = pl.sim.panel(n=40, periods=12, start=8, treated=10, staggered=False).data
    a = pl.geo.lift(p, 30, "did.twfe")
    b = pl.geo.lift(p, 60, "did.twfe")
    assert same(a.absolute, pl.did.twfe(p).absolute)
    assert a.iroas.value == pytest.approx(a.total.value / 30)
    assert [x * 2 for x in b.iroas] == pytest.approx(a.iroas)
    assert same(pl.rerun(a, p).iroas, a.iroas)
    assert pl.Effect.from_json(a.to_json()).iroas == a.iroas


@pytest.mark.parametrize("cost", [100, -100])
def test_geo_conformal_fixed_spend(cost: int) -> None:
    p = pl.sim.panel(n=40, periods=60, start=59, treated=1, staggered=False).data
    sc = pl.synth.sc(p, inference="conformal")
    assert sc.se is None and sc.absolute.low < sc.absolute.high
    e = pl.geo.lift(p, cost, "synth.sc", params={"inference": "conformal"})
    assert e.total == sc.absolute
    bounds = sorted([sc.absolute.low / cost, sc.absolute.high / cost])
    assert e.iroas == pytest.approx((sc.absolute.value / cost, *bounds))
