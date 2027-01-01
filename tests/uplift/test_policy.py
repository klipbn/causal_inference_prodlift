import numpy as np
import pandas as pd
import pytest

import prodlift as lift


def sample(seed=7):
    rng = np.random.default_rng(seed)
    x, z = rng.normal(size=(2, 1200))
    d = rng.integers(2, size=len(x))
    return lift.CrossSection(
        pd.DataFrame({"x": x, "z": z, "y": d * x + rng.normal(size=len(x)), "d": d}),
        "y",
        "d",
        ("x", "z"),
    )


def test_tree():
    cs = sample()
    x, z = cs.data[["x", "z"]].to_numpy().T
    p = lift.uplift.policy(cs, x * z, kind="tree")
    assert isinstance(p, lift.Policy)
    assert "x" in p.rules and "z" in p.rules
    assert np.mean(p.assign(cs.data) == (x * z > 0)) > 0.93
    assert len(p.evaluation_rows) == 600


def test_budget_and_report():
    cs = sample()
    p = lift.uplift.policy(cs, np.ones(1200), cost=0.1, budget=0.3)
    assert p.share == 3 / 1200 and p.cost == pytest.approx(0.3)
    assert np.array_equal(np.flatnonzero(p.assign(cs.data)), [0, 1, 2])
    p = lift.uplift.policy(cs, np.ones(1200))
    assert "no demonstrated" in str(p).splitlines()[0].lower()
    assert "не доказано" in p.summary(lang="ru").splitlines()[0].lower()
    assert p.value["all"] == (0, 0, 0)


def test_independent_model():
    cs = sample()
    model = lift.uplift.learner(cs)
    with pytest.warns(UserWarning, match="overlap"):
        lift.uplift.policy(cs, model)
    fresh = sample(8)
    p = lift.uplift.policy(fresh, model)
    assert np.array_equal(p.assign(cs.data), model.predict(cs.data) > 0)


@pytest.mark.parametrize(
    "kwargs", [{"cost": -1}, {"budget": -1}, {"value": np.inf}, {"kind": "bad"}]
)
def test_invalid(kwargs):
    with pytest.raises(lift.DataProblem):
        lift.uplift.policy(sample(), np.ones(1200), **kwargs)


def test_bound_predict_and_callable():
    cs = sample()
    model = lift.uplift.learner(cs)
    with pytest.warns(UserWarning, match="overlap"):
        lift.uplift.policy(cs, model.predict)
    p = lift.uplift.policy(cs, lambda x: x[:, 0], budget=0, cost=1)
    assert not p.assign([[4, 0]]).any()
    assert p.cost == 0 and p.value["none"] == (0, 0, 0)


def test_tree_breaks_ties_by_deployable_net_prediction():
    def score(x):
        return 2 + x[:, 0] ** 2

    p = lift.uplift.policy(sample(), score, kind="tree", cost=1, budget=1)
    batch = np.array([[5, 0], [7, 0], [6, 0]])
    assert p.assign(batch).tolist() == [False, True, False]
    assert "predicted" in p.summary("en")
    assert "прогноз" in p.summary("ru")


def test_vector_priority_on_identical_features_and_new_batches():
    x = np.zeros(200)
    d = np.tile([0, 1], 100)
    score = 2 + np.arange(200) % 7
    cs = lift.CrossSection(pd.DataFrame({"x": x, "d": d, "y": d * score}), "y", "d", ("x",))
    p = lift.uplift.policy(cs, score, kind="tree", cost=1, budget=4)
    for rows in (np.arange(len(x)), p.evaluation_rows):
        expected = np.argsort(-score[rows], kind="stable")[:4]
        np.testing.assert_array_equal(
            np.flatnonzero(p.assign(cs.data.iloc[rows])), sorted(expected)
        )
    batch = np.zeros((6, 1))
    with pytest.raises(lift.DataProblem, match="score"):
        p.assign(batch)
    assert p.assign(batch, score=[2, 4, 4, 3, 4, 3]).tolist() == [
        False,
        True,
        True,
        True,
        True,
        False,
    ]
    assert "score" in p.rules and "score" in p.summary("ru")


def test_vector_budget_binds_only_after_development():
    cs = sample()
    p = lift.uplift.policy(cs, np.full(1200, 2), kind="tree", cost=1, budget=1300)
    batch = np.zeros((1400, 2))
    assert p.assign(batch[:100]).all()
    with pytest.raises(lift.DataProblem, match="score"):
        p.assign(batch)
    score = np.repeat([2, 3], 700)
    for _ in range(2):
        chosen = np.flatnonzero(p.assign(batch, score=score))
        np.testing.assert_array_equal(chosen, np.r_[:600, 700:1400])
