import numpy as np
import pandas as pd
import pytest

import prodlift as lift


def test_forms() -> None:
    p = lift.sim.panel(n=200, periods=6, start=2, staggered=False, seed=8).data
    assert lift.did.etwfe(p).absolute.value == pytest.approx(lift.did.imputation(p).absolute.value)
    assert any("did.bacon" in c.text() for c in lift.did.twfe(p).checks)
    assert lift.did.lp(p, pre=1, post=1).absolute.value == pytest.approx(
        lift.did.stacked(p, pre=1, post=1).absolute.value
    )


@pytest.mark.parametrize("family", ["poisson", "logit"])
def test_metric(family: str) -> None:
    i, t = np.indices((4000, 2)).reshape(2, -1)
    g = i % 2
    rng = np.random.default_rng(42)
    if family == "poisson":
        y = rng.poisson(10 * (1 + g) * (1 + t) * (1 + g * t))
        truth = 40.0
        ratio = 1.0
    else:
        y = rng.binomial(1, 0.2 + 0.4 * g * t)
        truth = 0.4
        ratio = 2.0
    p = lift.Panel(pd.DataFrame({"i": i, "t": t, "g": g, "y": y}), "i", "t", "y", cohort="g")
    e = lift.did.etwfe(p, family=family)
    assert e.absolute.low < truth < e.absolute.high
    assert e.relative and e.relative.low < ratio < e.relative.high
    if family == "poisson":
        assert lift.did.etwfe(p).absolute.low > truth
