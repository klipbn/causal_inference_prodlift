import numpy as np
import pandas as pd
import pytest

import prodlift as lift


def test_pc_stability():
    pytest.importorskip("causallearn")
    rng = np.random.default_rng(24)
    x, y, z = rng.normal(size=(3, 500))
    d = pd.DataFrame({"x": x, "y": y, "z": x + y + z})
    g = lift.bridge.causal_learn.pc(d, bootstrap=20, seed=11)
    assert set(g.edges) == {("x", "z"), ("y", "z")}
    assert g.meta["test_alpha"] == pytest.approx(0.05 / 6)
    marginal = lift.bridge.causal_learn.pc(d, bootstrap=2, max_k=0)
    assert marginal.meta["test_alpha"] == pytest.approx(0.05 / 3)
    assert min(g.stability.values()) >= 0.9
    assert g.stability == lift.bridge.causal_learn.pc(d * 10, bootstrap=20, seed=11).stability


def test_sign():
    pytest.importorskip("pyfixest")
    d = pd.DataFrame(np.random.default_rng(2).normal(size=(100, 3)), columns=list("xyz"))
    fit = lift.bridge.pyfixest.feols
    with pytest.raises(lift.DataProblem):
        fit("y ~ x + z", d)
    e = fit("y ~ x + z", d, term="x")
    f = fit("y ~ x + z", d.assign(x=-d.x), term="x")
    assert e.absolute.value == pytest.approx(-f.absolute.value)
    assert e.absolute.low == pytest.approx(-f.absolute.high)
    assert e.meta["package_version"] and "data" not in e.meta["params"]


def test_bootstrap_frequency():
    pytest.importorskip("causallearn")
    from scipy.stats import norm

    x, y = np.random.default_rng(1).normal(size=(2, 100))
    d = pd.DataFrame({"x": x, "y": 0.3 * x + y})
    g = lift.bridge.causal_learn.pc(d, bootstrap=40, seed=2)
    assert len(g.ambiguous) == 1 and g.ambiguous == g.edges
    rng = np.random.default_rng(2)
    samples = d.to_numpy()[rng.integers(len(d), size=(40, len(d)))]
    r = np.array([np.corrcoef(sample.T)[0, 1] for sample in samples])
    detected = np.sqrt(len(d) - 3) * np.abs(np.arctanh(r)) > norm.ppf(0.975)
    assert 0 < detected.mean() < 1
    assert g.stability[g.edges[0]] == detected.mean()
