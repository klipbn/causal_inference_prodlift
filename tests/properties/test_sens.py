import pytest

import prodlift as pl
from prodlift.sens import evalue, ovb, rosenbaum, tipping_point


def test_ratios() -> None:
    assert evalue(pl.Interval(0.5, 0.4, 1.2)).limit == 1
    assert evalue(0.5).point == evalue(2.0).point
    with pytest.raises(pl.DataProblem):
        evalue(-1.0)


def test_pairs() -> None:
    r = rosenbaum([1.0, 2.0, 3.0, 4.0, 5.0])
    assert r.p_value == pytest.approx(1 / 32)
    assert (r.gamma / (1 + r.gamma)) ** 5 == pytest.approx(0.05)
    assert rosenbaum([-1.0, -1.0, 1.0]).gamma == 1


def test_threshold() -> None:
    assert tipping_point(3, 1).shift == 2
    assert tipping_point(-3, 1).shift == 0
    e = pl.Effect("ols", "y", "slope", pl.Interval(-2, -3, -1), se=0.5, meta={"df": 100})
    r = ovb(e)
    assert r.rv**2 / (1 - r.rv) == pytest.approx(0.16)


def test_matched_effect() -> None:
    import numpy as np
    import pandas as pd

    x = np.repeat(np.arange(10), 2)
    d = np.tile([0, 1], 10)
    cs = pl.CrossSection(pd.DataFrame({"x": x, "d": d, "y": x + d}), "y", "d", ("x",))
    e = pl.obs.match(cs, estimand="ATT", bias_adjust=False)
    assert rosenbaum(e).p_value == pytest.approx(2**-10)
    with pytest.raises(pl.DataProblem):
        rosenbaum(pl.obs.match(cs, estimand="ATE"))


def test_irm_zero_and_scale() -> None:
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(55)
    x, y = rng.normal(size=(2, 500))
    d = rng.binomial(1, 0.5, len(x))
    cs = pl.CrossSection(pd.DataFrame({"x": x, "d": d, "y": y + d}), "y", "d", ("x",))
    e = pl.obs.dml_irm(cs, seed=7, repeats=1)
    b = pl.sens.dml_ovb(e, 0, 0.3)
    assert [b.low, b.high] == pytest.approx(e.absolute[1:])
    assert pl.sens.dml_ovb(e, 0.25, 0.5).bias == pytest.approx(1, abs=0.15)
    with pytest.raises(pl.DataProblem):
        pl.sens.dml_ovb(e, 0.1, 1.0)
