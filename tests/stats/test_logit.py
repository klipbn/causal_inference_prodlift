import warnings

import numpy as np
import pytest

from prodlift.core.errors import DataProblem
from prodlift.stats.logit import Logit, fit


@pytest.mark.parametrize("y", [[0, 0, 1, 1], [1] * 4])
def test_separation(y):
    x = np.column_stack((np.ones(4), np.arange(4)))
    with pytest.warns(RuntimeWarning):
        result = fit(y, x)
    assert np.isfinite(result.coef).all()
    assert np.all((result.predict(x) > 0.5) == y)


def test_invalid():
    for y, w in [([0, 2], None), ([0, 1], [-1, 1]), ([0, 1], [0, 0])]:
        with pytest.raises(DataProblem):
            fit(y, [[1], [1]], weights=w)


def test_tuning():
    x = np.tile([[-1], [1]], (60, 1))
    y = (x[:, 0] > 0).astype(int)
    with pytest.warns(RuntimeWarning):
        model = Logit(penalties=(10.0, 0.01)).fit(x, y, sample_weight=np.ones(len(y)))
    assert model.l2_ == 0.01
    np.testing.assert_allclose(model.predict_proba(x).sum(axis=1), 1)
    np.testing.assert_allclose(model.predict(x), model.predict_proba(x)[:, 1])
    assert model.fit(x, np.tile([0, 0, 1, 1], 30)).l2_ == 10.0


def test_separated_classifier(monkeypatch):
    monkeypatch.setenv("PRODLIFT_LANG", "ru")
    with pytest.warns(RuntimeWarning, match="разделение"):
        model = Logit().fit([[-1], [1]] * 10, [0, 1] * 10)
    assert np.isfinite(model.predict_proba([[1]])).all()


@pytest.mark.parametrize("classifier", [False, True])
def test_ridge_masks_separation(classifier, monkeypatch):
    monkeypatch.setenv("PRODLIFT_LANG", "en")
    x = np.arange(5)[:, None]
    y = [0, 0, 0, 0, 1]
    if classifier:
        with pytest.warns(RuntimeWarning, match="separation"):
            model = Logit().fit(x, y)
        p = model.predict(x)
    else:
        design = np.column_stack((np.ones(5), x))
        with pytest.warns(RuntimeWarning, match="separation"):
            result = fit(y, design, l2=100)
        p = result.predict(design)
    assert np.isfinite(p).all()
    assert 0 < p.min() < p.max() < 0.5


def test_ridge_with_overlapping_classes():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        fit([0, 0, 1, 0, 0], [[1, i] for i in range(5)], l2=100)


def test_narrow_separation(monkeypatch):
    monkeypatch.setenv("PRODLIFT_LANG", "en")
    x = np.array([-1, -1e-10, 1e-10, 1, 2])[:, None]
    y = [0, 0, 1, 1, 1]
    design = np.column_stack((np.ones(len(y)), x))
    with pytest.warns(RuntimeWarning, match="separation"):
        result = fit(y, design, l2=100)
    assert np.isfinite(result.coef).all()
    with pytest.warns(RuntimeWarning, match="separation"):
        model = Logit().fit(x, y)
    assert np.isfinite(model.predict(x)).all()


@pytest.mark.parametrize("classifier", [False, True])
@pytest.mark.parametrize("d", [1e-10, 0.0])
@pytest.mark.parametrize("endpoint", [1, 3])
def test_oblique_separation(classifier, d, endpoint, monkeypatch):
    monkeypatch.setenv("PRODLIFT_LANG", "en")
    x = np.array(
        [
            [-2, 0],
            [0, -2],
            [1, -1 - d],
            [-1, 1 - d],
            [1, -1 + d],
            [-1, 1 + d],
            [0, 2],
            [2, 0],
            [endpoint, endpoint],
        ]
    )
    y = [0] * 4 + [1] * 5
    # x1 + x2 separates the classes strictly only for positive d.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if classifier:
            p = Logit().fit(x, y).predict(x)
        else:
            design = np.column_stack((np.ones(len(y)), x))
            p = fit(y, design, l2=100).predict(design)
    assert np.isfinite(p).all()
    assert len(caught) == int(d > 0)
    if d:
        assert caught[0].category is RuntimeWarning
        assert "separation" in str(caught[0].message)
