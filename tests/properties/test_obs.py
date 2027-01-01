import numpy as np
import pandas as pd
import pytest

from prodlift import CrossSection, obs


@pytest.mark.parametrize("name", ["ipw", "regression"])
@pytest.mark.parametrize("target", ["ATE", "ATT", "ATO"])
def test_weight_derivative(name, target):
    rng = np.random.default_rng(32)
    x, y = rng.normal(size=(2, 100))
    a = rng.binomial(1, 0.4 + 0.2 * (x > 0))
    df = pd.DataFrame({"y": y + x + a * x, "x": x, "a": a, "w": rng.uniform(0.5, 2, len(x))})

    def run(delta):
        data = df.assign(w=df.w + delta * (df.index == 1))
        return getattr(obs, name)(CrossSection(data, "y", "a", ("x",), weight="w"), target)

    e = run(0)
    assert e.claim == "association"
    slope = (run(0.0001).absolute.value - run(-0.0001).absolute.value) / 0.0002
    assert e.influence[1] == pytest.approx(df.w[1] * slope, abs=1e-8)
    assert e.se == pytest.approx(np.linalg.norm(e.influence))


@pytest.mark.parametrize("name", ["ipw", "regression"])
def test_population_contrast(name):
    # Equal strata with treatment fractions 1/4 and 1/2 and effects 1 and 4.
    x = np.repeat([0, 1], 8)
    a = np.array([1] * 2 + [0] * 6 + [1] * 4 + [0] * 4)
    y = 10 * x + a * (1 + 3 * x)
    cs = CrossSection(pd.DataFrame({"x": x, "a": a, "y": y}), "y", "a", ("x",))
    for target, expected in [("ATE", 2.5), ("ATT", 3), ("ATO", 19 / 7)]:
        assert getattr(obs, name)(cs, target).absolute.value == pytest.approx(expected)
