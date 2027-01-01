from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from prodlift import CrossSection, DataProblem, uplift


def sample(seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=600)
    d = rng.integers(2, size=len(x))
    return CrossSection(
        pd.DataFrame({"x": x, "d": d, "y": x + d * 3 * x + rng.normal(size=len(x))}),
        "y",
        "d",
        ("x",),
    )


def test_disjoint():
    train, validation, test = map(sample, range(3))
    model = uplift.learner(train, kind="t")
    result = uplift.select(validation, [replace(model, scores=np.full(600, np.nan))])
    np.testing.assert_allclose(result.predict(test.data), model.predict(test.data))
    assert result.overlaps(train) and result.overlaps(validation)
    assert not result.overlaps(test)
    with pytest.warns(UserWarning), pytest.raises(DataProblem):
        uplift.select(validation, [result])


def test_kinds():
    cs = sample(5)
    result = uplift.select(cs, ["s", "t"])
    assert result.effect.meta["selection"]["winner"] == "t"
    assert result.overlaps(cs)
    assert len(result.oof_scores) == 300


def test_constant_uses_only_training_oof():
    train, valid, test = map(sample, range(7, 10))
    model = uplift.learner(train)
    poor = replace(model, scores=np.full(600, 999.0), _predict=lambda x: np.full(len(x), 100.0))
    result = uplift.select(valid, [poor])
    assert result.effect.meta["selection"]["winner"] == "constant"
    np.testing.assert_allclose(result.predict(test.data), np.mean(model.oof_scores))
    assert result.overlaps(valid) and result.overlaps(train) and not result.overlaps(test)


@pytest.mark.parametrize("folds", [1, np.int64(1)])
def test_fitted_candidate_requires_cross_fitting(folds):
    model = uplift.learner(sample(0), kind="t")
    with pytest.raises(DataProblem, match="folds"):
        uplift.select(sample(1), [model], folds=folds)


def test_internal_split_allows_equal_observations():
    df = pd.DataFrame(
        {"x": [0, 1] * 400, "d": [0, 0, 1, 1] * 200, "y": [0, 0, 0, 1, 1, 1, 0, 1] * 100}
    )
    cs = CrossSection(df, "y", "d", ("x",))
    result = uplift.select(cs, ["t", "dr"])
    assert len(result.oof_scores) == result.effect.meta["selection"]["n"] == 400
    assert result.overlaps(cs)


def test_external_candidate_rejects_reindexed_training_row():
    train, valid = sample(0), sample(1)
    reused = pd.concat([valid.data.iloc[:-1], train.data.iloc[:1]], ignore_index=True)
    with pytest.warns(UserWarning), pytest.raises(DataProblem):
        uplift.select(replace(valid, data=reused), [uplift.learner(train)])


def test_internal_split_rejects_clusters():
    cs = sample(0)
    clustered = replace(cs, data=cs.data.assign(group=np.arange(600) // 2), cluster="group")
    with pytest.raises(DataProblem, match="cluster"):
        uplift.select(clustered, ["t", "dr"])
