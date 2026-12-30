import numpy as np
import pandas as pd
import pytest

from prodlift import CrossSection, uplift
from prodlift.stats.linear import Ridge


@pytest.mark.parametrize("kind", list("stxr") + ["dr"])
def test_constant_shift(kind):
    x = np.tile(np.arange(20.0), 10)
    d = np.repeat([0, 1], 100)
    cs = CrossSection(pd.DataFrame({"x": x, "d": d, "y": 3 * d + 2.0}), "y", "d", ("x",))
    m = uplift.learner(cs, kind=kind, folds=2, repeats=1)
    np.testing.assert_allclose(m.predict(cs.data), 3, atol=0.02)
    np.testing.assert_allclose(m.scores, 3, atol=1e-9)
    assert m.effect.meta["kind"] == kind


def test_interaction():
    # With balanced arms a pooled additive regression estimates the average.
    x = np.tile(np.linspace(-1, 1, 80), 4)
    d = np.repeat([0, 1], 160)
    y = x + d * (2 - 3 * x)
    cs = CrossSection(pd.DataFrame({"x": x, "d": d, "y": y}), "y", "d", ("x",))
    for kind in ("s", "t", "x", "r", "dr"):
        model = uplift.learner(cs, kind=kind, folds=2, repeats=1)
        expected = Ridge().fit(np.column_stack((x, d)), y).coef_[1] if kind == "s" else 2 - 3 * x
        np.testing.assert_allclose(model.predict(cs.data), expected, atol=1e-5)
