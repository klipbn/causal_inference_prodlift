import numpy as np
import pandas as pd
import pytest

from prodlift import Series, series
from tests.compare import same


class Biased:
    def fit(self, x, y):
        self.mean = 0.95 * y.mean()

    def predict(self, x):
        return np.full(len(x), self.mean)


def test_bias():
    s = Series(
        pd.DataFrame({"t": range(230), "y": np.repeat([100.0, 107.0], [220, 10])}), "t", "y", 220
    )
    e = series.counterfactual(s, model=Biased())
    assert e.absolute.value == pytest.approx(7)
    assert e.meta["bias"] == pytest.approx(5)
    assert e.claim == "forecast"


@pytest.mark.parametrize(
    "fn", [series.its, series.structural, lambda s: series.counterfactual(s, model=Biased())]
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
    e = series.structural(s, level="fixed")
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
    effect = series.structural(Series(frame, "t", "y", 220, ("x",)), level=level)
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


def test_fixed_student_prediction() -> None:
    from scipy.stats import t

    y = np.random.default_rng(42).normal(size=15)
    s = Series(pd.DataFrame({"t": range(15), "y": y}), "t", "y", 5)
    e = series.structural(s, level="fixed")
    se = y[:5].std(ddof=1) * np.sqrt(1 / 5 + 1 / 10)
    assert e.absolute.high == pytest.approx(e.absolute.value + t.ppf(0.975, 4) * se)


@pytest.mark.parametrize("level", ["local", "trend"])
def test_walk_regression_prediction(level: str) -> None:
    from scipy.stats import t

    x, y = np.random.default_rng(42).normal(size=(2, 31)).cumsum(axis=1)
    s = Series(pd.DataFrame({"t": range(31), "x": x, "y": y}), "t", "y", 19, ("x",))
    e = series.structural(s, level=level)
    design = np.diff(x[:19])[:, None]
    exposure = np.array([x[19:].mean() - x[18]])
    if level == "trend":
        design = np.column_stack((design, np.ones(18)))
        exposure = np.append(exposure, 6.5)
    beta = np.linalg.pinv(design) @ np.diff(y[:19])
    df = 18 - len(beta)
    scale = np.linalg.norm(np.diff(y[:19]) - design @ beta) / np.sqrt(df)
    h = np.arange(1, 13)
    variance = (
        np.minimum.outer(h, h).mean() + exposure @ np.linalg.inv(design.T @ design) @ exposure
    )
    gap = y[19:].mean() - y[18] - exposure @ beta
    radius = t.ppf(0.975, df) * scale * np.sqrt(variance)
    assert e.absolute.low <= gap - radius + 1e-10
    assert e.absolute.high >= gap + radius - 1e-10
    assert e.meta["walk_se"] == pytest.approx(scale * np.sqrt(variance))
    assert e.meta["walk_df"] == df
    assert e.p_value >= 2 * t.sf(abs(gap) / (scale * np.sqrt(variance)), df) - 1e-12
    if level == "trend":
        assert e.claim == "forecast"
        assert any(c.critical and c.status == "warn" for c in e.checks)


def test_fixed_regressor_uncertainty() -> None:
    from scipy.stats import t

    x, y = np.random.default_rng(42).normal(size=(2, 15)) + 100
    s = Series(pd.DataFrame({"t": range(15), "x": x, "y": y}), "t", "y", 5, ("x",))
    e = series.structural(s, level="fixed")
    centered = x[:5] - x[:5].mean()
    slope = centered @ (y[:5] - y[:5].mean()) / (centered @ centered)
    residual = y[:5] - y[:5].mean() - slope * centered
    delta = x[5:].mean() - x[:5].mean()
    variance = residual @ residual / 3 * (1 / 5 + 1 / 10 + delta**2 / (centered @ centered))
    assert e.se == pytest.approx(np.sqrt(variance))
    assert e.p_value == pytest.approx(2 * t.sf(abs(e.absolute.value) / np.sqrt(variance), 3))


@pytest.mark.parametrize(
    ("name", "n", "length"), [("counterfactual", 22, 25), ("structural", 51, 67), ("its", 22, 25)]
)
@pytest.mark.parametrize("shift", [0.0, np.spacing(7.3), -0.73, 0.73])
def test_flat_history(name: str, n: int, length: int, shift: float) -> None:
    from prodlift.stats.linear import Ridge

    t = np.arange(length)
    s = Series(pd.DataFrame({"t": t, "y": 7.3 + shift * (t >= n)}), "t", "y", n)
    kwargs = {"model": Ridge()} if name == "counterfactual" else {}
    e = getattr(series, name)(s, **kwargs)
    if abs(shift) < 0.01:
        assert e.absolute.value == e.total.value == 0
        assert e.absolute.low <= 0 <= e.absolute.high
        assert e.p_value == 1
        assert (e.tables["forecast"]["effect"] == 0).all()
    else:
        assert e.absolute.value == pytest.approx(shift)
        assert e.total.value == pytest.approx(shift * (length - n))
    (warning,) = [c for c in e.checks if c.id == "series.flat"]
    assert warning.status == "warn" and warning.text("ru") != warning.text("en")
    assert e.claim == "forecast"


@pytest.mark.parametrize("shift", [0.0, 0.73])
@pytest.mark.parametrize("name", ["its", "structural", "counterfactual"])
def test_flat_with_control_jump(name: str, shift: float) -> None:
    from prodlift.stats.linear import Ridge

    t = np.arange(25)
    frame = pd.DataFrame({"t": t, "y": 7.3 + shift * (t >= 22), "x": 7.3 + 0.73 * (t >= 22)})
    s = Series(frame, "t", "y", 22, ("x",))
    kwargs = {"model": Ridge()} if name == "counterfactual" else {}
    e = getattr(series, name)(s, **kwargs)
    assert e.absolute.value == pytest.approx(shift)
    assert any(c.id == "series.shift" and c.status == "warn" for c in e.checks)
    assert any(c.id == "series.flat" for c in e.checks)
    if not shift:
        assert e.p_value == 1 and e.absolute.low <= 0 <= e.absolute.high


def test_placebo_selects_controls_at_origin() -> None:
    from prodlift.stats.linear import Ridge

    t = np.arange(25)
    frame = pd.DataFrame({"t": t, "y": np.sin(t), "x": 7.3 + 0.73 * (t >= 13)})

    def errors(cols):
        s = Series(frame, "t", "y", 22, cols)
        return series.counterfactual(s, model=Ridge()).tables["placebo"].set_index("origin").error

    assert errors(("x",)).loc[13] == pytest.approx(errors(()).loc[13])


def test_flat_target_ignores_varying_features() -> None:
    class Echo(Biased):
        def predict(self, x):
            return x[:, 0]

    t = np.arange(25)
    s = Series(pd.DataFrame({"t": t, "y": 7.3, "x": t**2}), "t", "y", 22, ("x",))
    e = series.counterfactual(s, model=Echo())
    assert e.absolute.value == e.se == 0 and e.p_value == 1


@pytest.mark.parametrize("level", ["local", "trend", "fixed", "counterfactual"])
def test_ignore_flat_regressor_only(level: str) -> None:
    from prodlift.stats.linear import Ridge

    t = np.arange(25)
    x = 7.3 + np.spacing(7.3) * (t % 2) + 0.73 * (t >= 22)
    frame = pd.DataFrame({"t": t, "y": np.sin(t), "x": x, "z": np.cos(t)})

    def fit(cols):
        s = Series(frame, "t", "y", 22, cols)
        if level == "counterfactual":
            return series.counterfactual(s, model=Ridge())
        return series.structural(s, level=level)

    actual = fit(("x", "z"))
    expected = fit(("z",))
    assert same(actual.absolute, expected.absolute)
    assert any(c.id == "series.shift" and c.params["control"] == "x" for c in actual.checks)


@pytest.mark.parametrize("change", [0.0, 0.5])
def test_roundoff_is_not_a_pretrend(change: float) -> None:
    t = np.arange(100)
    x = 7.3 + np.spacing(7.3) * ((t >= 5) & (t < 10))
    df = pd.DataFrame({"t": t, "y": x + (t >= 10) * change, "x": x})
    e = series.its(Series(df, "t", "y", 10, controls=("x",)))
    assert e.absolute.value == pytest.approx(change, abs=1e-14)
    assert all(c.id != "series.shift" for c in e.checks)
    if not change:
        assert e.p_value == 1 and e.absolute.low <= 0 <= e.absolute.high
