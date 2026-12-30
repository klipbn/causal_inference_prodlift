import numpy as np
import pandas as pd
import pytest

from prodlift import CrossSection
from prodlift.uplift import learner, qini, rate


def test_grouped():
    df = pd.DataFrame({"y": [1, 0, 0, 1] * 4, "d": [1, 0, 1, 0] * 4, "x": [1, 1, 0, 0] * 4})
    cs = CrossSection(df, "y", "d")
    curve = qini(cs, df.x)
    np.testing.assert_equal(curve.n, [0, 8, 16])
    np.testing.assert_equal(curve.qini, [0, 4, 0])
    np.testing.assert_equal(curve.uplift, [0, 8, 0])
    assert rate(cs, df.x, "qini").value == pytest.approx(0.25)
    assert rate(cs, df.x).value == pytest.approx(
        np.mean([1] * 8 + [16 / i - 1 for i in range(9, 17)])
    )
    assert rate(cs, np.ones(16)) == (0, 0, 0)
    assert qini(cs, np.ones(16)).qini_auc == 0


def test_training_bias():
    from sklearn.tree import DecisionTreeRegressor

    rng = np.random.default_rng(5)

    def sample():
        df = pd.DataFrame(
            {
                "x": rng.normal(size=800),
                "d": rng.integers(2, size=800),
                "y": rng.integers(2, size=800),
            }
        )
        return CrossSection(df, "y", "d", ("x",))

    train = sample()
    model = learner(train, effect_model=DecisionTreeRegressor(random_state=1))
    with pytest.warns(UserWarning):
        apparent = qini(train, model).qini_auc
    with pytest.warns(UserWarning):
        rate(train, model)
    held_out = qini(sample(), model).qini_auc
    print("training, held out", apparent, held_out)
    assert apparent > held_out + 0.3
