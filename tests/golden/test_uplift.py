from importlib.util import find_spec

import numpy as np
import pandas as pd
import pytest

import prodlift as lift
from prodlift import obs, uplift
from prodlift.bridge import causalml, stochtree
from prodlift.bridge.econml import forest
from prodlift.stats import crossfit
from tests.compare import same


@pytest.mark.parametrize("options", [{}, {"repeats": 2}, {"repeats": 4}])
@pytest.mark.parametrize(
    "fit",
    [
        uplift.learner,
        *[
            pytest.param(
                fn, marks=pytest.mark.skipif(find_spec(pkg) is None, reason=f"requires {pkg}")
            )
            for pkg, fn in (("causalml", causalml.tree), ("stochtree", stochtree.bcf))
        ],
        pytest.param(
            forest,
            marks=pytest.mark.skipif(find_spec("econml") is None, reason="requires forest extra"),
        ),
    ],
)
def test_random_assignment(options, fit):
    rng = np.random.default_rng(37)
    x = rng.normal(size=1200)
    d = rng.integers(2, size=len(x))
    cs = lift.CrossSection(
        pd.DataFrame({"x": x, "d": d, "y": x + d + rng.normal(size=len(x))}), "y", "d", ("x",)
    )
    model = fit(cs, **options)
    ref = obs.aipw(cs, **options).absolute.value
    print("AIPW", ref, "score mean", model.scores.mean())
    assert abs(model.scores.mean() - ref) < 1e-9
    assert same(lift.rerun(model.effect, cs).absolute, model.effect.absolute)


@pytest.mark.parametrize("weighted", [False, True])
def test_trimmed_decomposition(weighted):
    rng = np.random.default_rng(24)
    x = rng.normal(size=(60, 8))
    d = rng.integers(2, size=60)
    y = x[:, 0] + d + rng.normal(size=60)
    df = pd.DataFrame(x, columns=list("abcefghi"))
    w = np.linspace(0.95, 1.05, len(x)) if weighted else np.ones(len(x))
    cs = lift.CrossSection(
        df.assign(d=d, y=y, w=w), "y", "d", tuple(df), weight="w" if weighted else None
    )
    model = uplift.learner(cs, repeats=2)
    ref = obs.aipw(cs, repeats=2).absolute.value
    print("trim weighted", weighted, "AIPW", ref, "score mean", model.scores.mean())
    assert abs(model.scores.mean() - ref) < 1e-9

    splits = np.random.default_rng(0)
    raw = []
    contributions = []
    for _ in range(2):
        parts = crossfit.folds(len(x), 5, strata=d, rng=splits)
        score = uplift.learner(cs, folds=parts).oof_scores
        raw.append(score)
        keep = np.isfinite(score)
        contributions.append(np.nan_to_num(score) * w / w[keep].sum() * len(x))
    assert np.any(np.isnan(raw[0]) != np.isnan(raw[1]))
    np.testing.assert_allclose(model.oof_scores, np.mean(raw, axis=0), rtol=0, atol=1e-12)
    np.testing.assert_allclose(model.scores, np.mean(contributions, axis=0), rtol=0, atol=1e-12)
    assert model.effect.meta["score_trimmed"] == {
        str(i): np.flatnonzero(np.isnan(row)).tolist() for i, row in enumerate(raw)
    }
