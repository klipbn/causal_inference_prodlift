import numpy as np
import pytest

from prodlift import sim


@pytest.mark.parametrize(
    "make", [sim.trial, sim.panel, sim.series, sim.cross_section, sim.threshold]
)
def test_potential(make):
    s = make(seed=9, heterogeneity=0.7)
    f = s.data.data
    zero = make(seed=9, effect=0, heterogeneity=0).data.data
    np.testing.assert_allclose(f.y - zero.y, f.d * (f.y1 - f.y0), atol=1e-12)
    assert s.truth["ATT"] == pytest.approx((f.y - zero.y)[f.d == 1].mean())
