import os
import sys
from importlib.metadata import version
from importlib.util import find_spec

import numpy as np
import pandas as pd
import pytest

import prodlift as lift
from prodlift import bridge

PACKAGES = ("causalml", "stochtree", "dowhy", "causalpy")
required = os.getenv("PRODLIFT_BRIDGE")


def sample():
    rng = np.random.default_rng(12)
    x = rng.normal(size=800)
    d = rng.integers(2, size=len(x))
    y = x + d * (1 + 3 * np.sign(x)) + rng.normal(size=len(x))
    return lift.CrossSection(pd.DataFrame({"x": x, "d": d, "y": y}), "y", "d", ("x",))


def panel():
    rng = np.random.default_rng(123)
    a, b = rng.normal(size=(2, 40))
    t = np.arange(40)
    y = 0.25 * a + 0.75 * b + 3 * (t >= 30) + rng.normal(0, 0.1, len(t))
    df = pd.DataFrame({"i": np.repeat(range(3), 40), "t": np.tile(t, 3), "y": np.r_[y, a, b]})
    return lift.Panel(
        df.assign(d=((df.i == 0) & (df.t >= 30)).astype(int)), "i", "t", "y", treated="d"
    )


@pytest.mark.parametrize("package", PACKAGES)
@pytest.mark.parametrize("lang", ["ru", "en"])
def test_missing(monkeypatch, package, lang):
    monkeypatch.setattr(lift.options, "lang", lang)
    monkeypatch.setitem(sys.modules, package, None)
    calls = {
        "causalml": [(bridge.causalml.tree, 1)],
        "stochtree": [(bridge.stochtree.bcf, 1)],
        "dowhy": [(bridge.dowhy.refute, 2), (bridge.dowhy.attribute, 3)],
        "causalpy": [(bridge.causalpy.synthetic_control, 1)],
    }
    for fn, n in calls[package]:
        with pytest.raises(lift.MissingExtra, match="pip install"):
            fn(*([None] * n))


def check_meta(obj, p):
    assert obj.meta["package"] == p and obj.meta["package_version"] == version(p)


@pytest.mark.parametrize(
    "package", [required] if required else [p for p in PACKAGES if find_spec(p)]
)
def test_model(package):
    assert package in PACKAGES and find_spec(package)
    if package == "causalpy":
        data = panel()
        e = bridge.causalpy.synthetic_control(data, draws=150, tune=150, seed=8)
        check_meta(e, package)
        print(package, e.absolute)
        assert abs(e.absolute.value - 3) < 0.15 and e.absolute.low < 3 < e.absolute.high
        assert lift.refute.run(e, data, ["inject"]).checks[0].status == "pass"
        return
    cs = sample()
    if package == "dowhy":
        report = bridge.dowhy.refute(lift.obs.aipw(cs), cs)
        check_meta(report, package)
        assert report.checks[0].status == "pass"
        df = cs.data[["x", "y"]]
        c = bridge.dowhy.attribute(df, df.assign(y=df.y + 4), lift.dag.Graph("x -> y"))
        check_meta(c, package)
        print(c.table, report.checks)
        assert c.total == pytest.approx(4)
        assert c.table.loc["y", "contribution"] == pytest.approx(4, abs=0.3)
        return
    fit = bridge.causalml.tree if package == "causalml" else bridge.stochtree.bcf
    model = fit(cs, seed=4)
    check_meta(model, package)
    pred = model.predict([[-1], [1]])
    print(package, pred, model.scores.mean())
    assert model.spec.tier == "validated"
    assert pred[0] < 0 < pred[1]
    np.testing.assert_allclose(fit(cs, seed=4).predict([[-1], [1]]), pred)
    assert model.scores.mean() == pytest.approx(lift.obs.aipw(cs, seed=4).absolute.value, abs=1e-9)
    assert lift.refute.run(model.effect, cs, ["noise_covariate"]).checks[0].status == "pass"
