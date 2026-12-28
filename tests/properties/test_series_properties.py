import numpy as np
import pandas as pd
import pytest

from prodlift import Series, series


class Biased:
    def fit(self, x, y):
        self.mean = 0.95 * y.mean()

    def predict(self, x):
        return np.full(len(x), self.mean)


def test_bias():
    s = Series(
        pd.DataFrame({"t": range(230), "y": np.repeat([100.0, 107.0], [220, 10])}), "t", "y", 220
    )
    e = series.counterfactual(s, Biased())
    assert e.absolute.value == pytest.approx(7)
    assert e.meta["bias"] == pytest.approx(5)
    assert e.claim == "forecast"


@pytest.mark.parametrize(
    "fn", [series.its, series.structural, lambda s: series.counterfactual(s, Biased())]
)
def test_shift(fn):
    t = np.arange(550)
    x, y = np.random.default_rng(17).normal(100, 0.3, (2, len(t)))
    x[t >= 530] *= 1.1
    s = Series(pd.DataFrame({"t": t, "x": x, "y": y}), "t", "y", 530, ("x",))
    e = fn(s)
    assert e.claim == "forecast"
    assert any(c.status == "warn" and c.params.get("control") == "x" for c in e.checks)


def test_fixed_mean_and_joint_variance():
    y = np.arange(12.0)
    s = Series(pd.DataFrame({"t": range(12), "y": y}), "t", "y", 8)
    e = series.structural(s, "fixed")
    assert e.counterfactual == pytest.approx(y[:8].mean())
    assert e.se**2 == pytest.approx(y[:8].var(ddof=1) * (1 / 8 + 1 / 4))
    assert series.its(s).absolute.value == pytest.approx(0, abs=1e-10)


@pytest.mark.parametrize(("shift", "status"), [(0, "pass"), (10, "warn")])
def test_constant_its_control(shift: int, status: str) -> None:
    t = np.arange(230)
    frame = pd.DataFrame({"t": t, "x": 100 + shift * (t >= 220), "y": np.sin(t)})
    effect = series.its(Series(frame, "t", "y", 220, ("x",)))
    (check,) = [c for c in effect.checks if c.params.get("control") == "x"]
    assert check.status == status
    assert check.statistic == pytest.approx(shift)


@pytest.mark.parametrize("level", ["local", "trend", "fixed"])
@pytest.mark.parametrize(("shift", "status"), [(0, "pass"), (10, "warn")])
def test_constant_structural_control(level: str, shift: int, status: str) -> None:
    t = np.arange(230)
    frame = pd.DataFrame({"t": t, "x": 100 + shift * (t >= 220), "y": np.sin(t)})
    effect = series.structural(Series(frame, "t", "y", 220, ("x",)), level)
    (check,) = [c for c in effect.checks if c.params.get("control") == "x"]
    assert check.status == status
    assert check.statistic == pytest.approx(shift)
    assert effect.claim == "forecast"


def test_walk_interval_joint_student_prediction() -> None:
    from scipy.stats import t

    from prodlift.series.structural import _walk_interval

    y = np.array([2.0, 4.0, 3.0, 5.0, 6.0, 4.0, 3.0, 1.0])
    horizons = np.arange(1, 5)
    covariance = np.minimum.outer(horizons, horizons) * (4 + 1 + 4) / 3
    radius = t.ppf(0.975, 3) * np.sqrt(covariance.mean())
    np.testing.assert_allclose(_walk_interval(y, 4), [5 - radius, 5 + radius])
