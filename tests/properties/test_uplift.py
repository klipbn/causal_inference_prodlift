import numpy as np
import pandas as pd
import pytest

from prodlift import CrossSection, uplift
from prodlift.stats import crossfit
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


def test_even_repeats_average_middle_oof_scores():
    rng = np.random.default_rng(37)
    x = rng.normal(size=600)
    d = rng.integers(2, size=len(x))
    df = pd.DataFrame({"x": x, "d": d, "y": x + d + rng.normal(size=len(x))})
    cs = CrossSection(df, "y", "d", ("x",))
    splits = np.random.default_rng(17)
    scores = []
    for _ in range(4):
        parts = crossfit.folds(len(x), 3, strata=df.d, rng=splits)
        scores.append(uplift.learner(cs, folds=parts).scores)
    scores.sort(key=np.mean)
    actual = uplift.learner(cs, folds=3, repeats=4, seed=17)
    np.testing.assert_allclose(actual.scores, (scores[1] + scores[2]) / 2, rtol=0, atol=1e-12)
    np.testing.assert_allclose(actual.oof_scores, np.mean(scores, axis=0), rtol=0, atol=1e-12)
