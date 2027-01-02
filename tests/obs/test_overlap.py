import numpy as np
import pandas as pd
import pytest

import prodlift as lift
from prodlift.core.contracts import CrossSection
from prodlift.core.errors import DataProblem, NotIdentified
from prodlift.obs._overlap import diagnose, make_effect
from tests.compare import same


def sample():
    return CrossSection(
        pd.DataFrame({"y": range(8), "d": [0] * 4 + [1] * 4, "x": [0, 0, 0, 1, 0, 1, 1, 1]}),
        "y",
        "d",
        ("x",),
    )


def test_balance():
    cs = sample()
    original = cs.data.copy()
    w = np.array([1, 1, 1, 3, 3, 1, 1, 1.0])
    a = diagnose(cs, weights=w)
    assert a.status == "pass"
    assert a.balance.loc["x", "before"] == pytest.approx(1)
    assert a.balance.loc["x", "after"] == pytest.approx(0)
    assert a.groups.ess.tolist() == pytest.approx([3, 3])
    assert a.groups.max_weight.tolist() == [3, 3]
    pd.testing.assert_frame_equal(cs.data, original)


def test_trim():
    cs = sample()
    p = np.array([0, 0.2, 0.3, 0.5, 0.3, 0.5, 0.6, 1])
    a = diagnose(cs, propensity=p, trim=0.1, post_treatment=("x",))
    assert a.weights.tolist() == [0, 1, 1, 1, 1, 1, 1, 0]
    assert a.outside_fraction == 0.5
    assert a.trimmed_fraction == 0.25
    assert any(c.id == "obs.post_treatment" and c.status == "warn" for c in a.checks)
    e = make_effect(cs, a, method="obs.ipw", estimand="ATT", estimate=1.0, se=0.5)
    assert "ATT" in e.estimand and "trim" in e.estimand
    assert e.meta["trimmed_fraction"] == 0.25
    assert e.tables["weights"].weight.tolist() == a.weights.tolist()
    assert e.to_json()
    for c in e.checks:
        assert c.text("en") != c.text("ru")


def test_ipw_rejects_separation_only(monkeypatch):
    """Some numpy builds for macOS warn about correct matrix products."""
    import warnings

    from prodlift.stats import logit

    fit, cs = logit.fit, sample()

    def noisy(*args, **kwargs):
        warnings.warn("divide by zero encountered in matmul", RuntimeWarning, stacklevel=2)
        return fit(*args, **kwargs)

    expected = lift.obs.ipw(cs).absolute
    monkeypatch.setattr(logit, "fit", noisy)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        assert same(lift.obs.ipw(cs).absolute, expected)
        separated = CrossSection(cs.data.assign(x=cs.data.d), "y", "d", ("x",))
        with pytest.raises(NotIdentified, match="logistic"):
            lift.obs.ipw(separated)


def test_separation_and_ess():
    cs = sample()
    data = cs.data.assign(x=cs.data.d)
    a = diagnose(CrossSection(data, "y", "d", ("x",)))
    assert any(c.id == "obs.predictor" and c.status == "warn" for c in a.checks)
    assert a.status == "fail"
    b = diagnose(cs, weights=[0, 0, 0, 1, 0, 1, 1, 1])
    assert any(c.id == "obs.ess" and c.status == "fail" and c.critical for c in b.checks)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"weights": [1]},
        {"weights": [-1] * 8},
        {"propensity": [np.nan] * 8},
        {"trim": 0.1},
        {"post_treatment": ("z",)},
    ],
)
def test_invalid(kwargs):
    with pytest.raises(DataProblem):
        diagnose(sample(), **kwargs)


def test_near_predictor():
    d = np.arange(400) % 2
    x = 1 - d
    x[:2] = d[:2]
    cs = CrossSection(pd.DataFrame({"y": d, "d": d, "x": x}), "y", "d", ("x",))
    c = next(c for c in diagnose(cs).checks if c.id == "obs.predictor")
    assert c.status == "warn"
    assert c.statistic == pytest.approx(0.995)
    assert c.text("en") != c.text("ru")


def test_sampling_and_adjustment_weights():
    from prodlift.core.errors import NotIdentified

    data = sample().data.assign(w=np.arange(1, 9))
    cs = CrossSection(data, "y", "d", ("x",), weight="w")
    p = [0.1, 0.1, 0.2, 0.3, 0.4, 0.5, 0.9, 0.91]
    a = diagnose(cs, weights=np.full(8, 2.0), propensity=p, trim=0.1)
    assert a.weights.tolist() == [2, 4, 6, 8, 10, 12, 14, 0]
    assert a.trimmed_fraction == 0.125
    with pytest.raises(NotIdentified):
        diagnose(cs, propensity=p, trim=0.35)


@pytest.mark.parametrize("errors", [1, 2])
def test_nonmonotone_predictor(errors: int) -> None:
    d = np.repeat([0, 1], 100)
    x = np.r_[np.zeros(99), 1, 0, np.tile([-1, 1], 49), 1]
    if errors == 2:
        x[0], x[-1] = 1, 0
    cs = CrossSection(pd.DataFrame({"y": d, "d": d, "x": x}), "y", "d", ("x",))
    result = diagnose(cs)
    predictors = [c for c in result.checks if c.id == "obs.predictor"]
    if errors == 1:
        assert result.status == "warn"
        assert len(predictors) == 1
        assert predictors[0].status == "warn"
        assert predictors[0].statistic == pytest.approx(0.99)
    else:
        assert not predictors


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_alternating_predictor(dtype: type) -> None:
    x = np.tile(np.arange(5), 100).astype(dtype)
    d = x % 2
    d[[0, 1]] = 1 - d[[0, 1]]
    cs = CrossSection(pd.DataFrame({"y": d, "d": d, "x": x}), "y", "d", ("x",))
    result = diagnose(cs)
    assert result.status == "warn"
    (check,) = [c for c in result.checks if c.id == "obs.predictor"]
    assert check.status == "warn"
    assert check.statistic == pytest.approx((199 / 200 + 299 / 300) / 2)


def test_unique_values_do_not_predict_by_lookup() -> None:
    x = np.arange(500)
    d = x % 2
    cs = CrossSection(pd.DataFrame({"y": d, "d": d, "x": x}), "y", "d", ("x",))
    assert not any(c.id == "obs.predictor" for c in diagnose(cs).checks)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_local_predictor_is_permutation_invariant(dtype: type) -> None:
    x = np.arange(500)
    d = x // 100 % 2
    d[[0, 100]] = 1 - d[[0, 100]]
    data = pd.DataFrame({"y": d, "d": d, "x": x.astype(dtype)})
    scores = []
    for frame in (data, data.sample(frac=1, random_state=83)):
        cs = CrossSection(frame, "y", "d", ("x",))
        result = diagnose(cs)
        assert result.status == "warn"
        (check,) = [c for c in result.checks if c.id == "obs.predictor"]
        assert check.status == "warn"
        scores.append(check.statistic)
    assert scores[0] == scores[1] >= 0.99
