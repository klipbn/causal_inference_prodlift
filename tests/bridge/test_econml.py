import sys
from importlib.util import find_spec

import numpy as np
import pandas as pd
import pytest

import prodlift as lift
from prodlift import uplift
from prodlift.bridge.econml import forest


def sample(seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=1200)
    d = rng.integers(2, size=len(x))
    y = x + d * np.sign(x) * 3 + rng.normal(size=len(x))
    return lift.CrossSection(pd.DataFrame({"x": x, "d": d, "y": y}), "y", "d", ("x",))


@pytest.mark.parametrize("lang", ["ru", "en"])
def test_missing(monkeypatch, lang):
    monkeypatch.setitem(sys.modules, "econml.grf", None)
    monkeypatch.setattr(lift.options, "lang", lang)
    with pytest.raises(lift.MissingExtra, match=r'pip install "prodlift\[forest\]"'):
        forest(sample(0))


@pytest.mark.skipif(find_spec("econml") is None, reason="requires forest extra")
def test_forest(monkeypatch):
    from econml.grf import CausalForest

    train, valid, test = map(sample, range(3))
    calls = []
    original = CausalForest.fit

    def audit(self, X, T, y, **kwargs):
        calls.append(self)
        assert np.all(np.abs(T) < 1)
        return original(self, X, T, y, **kwargs)

    monkeypatch.setattr(CausalForest, "fit", audit)
    model = forest(train, n_estimators=32, seed=3)
    assert calls[0].n_estimators == 32
    assert model.spec.id == "uplift.learner" and model.effect.meta["kind"] == "forest"
    assert abs(model.scores.mean() - lift.obs.aipw(train, seed=3).absolute.value) < 1e-9
    np.testing.assert_allclose(model.oof_scores, uplift.learner(train, seed=3).oof_scores)
    np.testing.assert_allclose(
        model.predict(test.data), calls[0].predict(test.data[["x"]].to_numpy()).ravel()
    )
    assert uplift.rate(test, model).low > 0
    groups = uplift.gates(test, model, groups=2)
    assert groups[0].absolute.high < 0 < groups[1].absolute.low
    assert uplift.policy(test, model).value["all"].low > 0
    with pytest.warns(UserWarning), pytest.raises(lift.DataProblem):
        uplift.select(train, [model])
    selected = uplift.select(valid, [model])
    assert selected.effect.meta["selection"]["winner"] == "forest"
    for used in (train, valid):
        with pytest.warns(UserWarning):
            uplift.policy(used, selected)
    assert not selected.overlaps(test)
    assert uplift.policy(test, selected).value["none"].low > 0
    with pytest.raises(lift.DataProblem):
        forest(train, folds=1)


def test_registry():
    assert set(lift.methods("uplift").id) == {
        f"uplift.{k}" for k in ("learner", "qini", "rate", "gates", "policy", "segments")
    }


def test_targeting_example():
    import runpy
    from pathlib import Path

    report = runpy.run_path(str(Path(__file__).parents[2] / "examples/targeting.py"))["report"]
    assert report(False).startswith("Не стройте таргетинг")
    result = report()
    assert result.startswith("Показывайте скидку")
    assert "визиты ≤ 4" in result
    assert "Никому  0 ₽" in result
    for name in ("Всем", "Политика", "Политика минус всем"):
        row = next(line for line in result.splitlines() if line.startswith(name + "  "))
        assert "₽" in row and "95% ДИ" in row
