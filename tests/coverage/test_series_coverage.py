import os

import numpy as np
import pandas as pd
import pytest

from prodlift import Series, series


class Baseline:
    def fit(self, x, y):
        self.mean = 0.95 * y.mean()

    def predict(self, x):
        return np.full(len(x), self.mean)


@pytest.mark.parametrize("name", ["its", "structural", "counterfactual"])
def test_series_null(name):
    runs = int(os.getenv("PRODLIFT_RUNS", "300"))
    rng = np.random.default_rng(42)
    estimates = []
    for _ in range(runs):
        h = 200 if name == "its" else 10
        x, y = rng.normal(size=(2, 500 + h))
        if name == "structural":
            x = x.cumsum()
            y = y.cumsum() + 0.5 * x
        s = Series(
            pd.DataFrame({"t": range(len(x)), "x": x + 100, "y": y + 100}), "t", "y", 500, ("x",)
        )
        estimates.append(
            getattr(series, name)(s, **({"model": Baseline()} if name == "counterfactual" else {}))
        )
    coverage = np.mean([e.absolute.low <= 0 <= e.absolute.high for e in estimates])
    size = np.mean([e.p_value < 0.05 for e in estimates])
    bias = abs(np.mean([e.absolute.value for e in estimates])) / np.mean([e.se for e in estimates])
    warnings = np.mean([any(c.status == "warn" for c in e.checks) for e in estimates])
    print(name, runs, coverage, size, bias, warnings)
    low, high, limit, cap = (
        (0.935, 0.965, 0.1, 0.065) if runs >= 2000 else (0.91, 0.985, 0.2, 0.085)
    )
    assert low <= coverage <= high and size <= cap and bias <= limit and warnings <= 0.1


@pytest.mark.parametrize("name", ["its", "structural", "counterfactual"])
def test_mixed_controls(name: str) -> None:
    runs = int(os.getenv("PRODLIFT_RUNS", "300"))
    rng = np.random.default_rng(42)
    false_alarms = 0
    detections = 0
    for _ in range(runs):
        x, z, y = rng.normal(100, 0.3, (3, 550))
        x[530:] *= 1.1
        frame = pd.DataFrame({"t": range(550), "x": x, "z": z, "y": y})
        s = Series(frame, "t", "y", 530, ("z", "x"))
        e = (
            series.counterfactual(s, model=Baseline())
            if name == "counterfactual"
            else getattr(series, name)(s)
        )
        statuses = {c.params["control"]: c.status for c in e.checks if "control" in c.params}
        detections += statuses["x"] == "warn"
        false_alarms += statuses["z"] != "pass"
    print(name, runs, detections, false_alarms)
    assert detections == runs
    assert false_alarms <= 0.1 * runs


def test_short_its_control() -> None:
    runs = int(os.getenv("PRODLIFT_RUNS", "300"))
    rng = np.random.default_rng(42)
    warnings = 0
    for _ in range(runs):
        x, y = rng.normal(100, 0.3, (2, 31))
        frame = pd.DataFrame({"t": range(31), "x": x, "y": y})
        effect = series.its(Series(frame, "t", "y", 19, ("x",)))
        (check,) = [c for c in effect.checks if c.params.get("control") == "x"]
        warnings += check.status == "warn"
    print("short ITS", runs, warnings)
    assert warnings <= 0.1 * runs


def test_short_structural_control() -> None:
    runs = int(os.getenv("PRODLIFT_RUNS", "300"))
    rng = np.random.default_rng(42)
    warnings = 0
    for _ in range(runs):
        x, y = rng.normal(size=(2, 31)).cumsum(axis=1) + 100
        frame = pd.DataFrame({"t": range(31), "x": x, "y": y})
        effect = series.structural(Series(frame, "t", "y", 19, ("x",)))
        (check,) = [c for c in effect.checks if c.params.get("control") == "x"]
        warnings += check.status == "warn"
    print("short structural", runs, warnings)
    assert warnings <= 0.1 * runs


@pytest.mark.parametrize("level", ["fixed", "trend", "local"])
def test_short_prediction(level: str) -> None:
    runs = int(os.getenv("PRODLIFT_RUNS", "300"))
    rng = np.random.default_rng(42)
    warnings = rejections = misses = 0
    for _ in range(runs):
        n, m = (5, 15) if level == "fixed" else (19, 31)
        data = rng.normal(size=(2, m))
        x, y = (data if level == "fixed" else data.cumsum(axis=1)) + 100
        frame = pd.DataFrame({"t": range(m), "x": x, "y": y})
        e = series.structural(Series(frame, "t", "y", n, ("x",)), level=level)
        warnings += any(c.status == "warn" and c.params.get("control") == "x" for c in e.checks)
        rejections += e.p_value < 0.05
        misses += not e.absolute.low <= 0 <= e.absolute.high
    print(level, runs, warnings, rejections, misses)
    assert warnings <= 0.1 * runs
    assert max(rejections, misses) <= runs * (0.065 if runs >= 2000 else 0.085)
    if level in ("fixed", "local"):
        low, high = (0.935, 0.965) if runs >= 2000 else (0.91, 0.985)
        assert low <= 1 - misses / runs <= high


@pytest.mark.parametrize(("pre", "post", "rho"), [(40, 20, 0.0), (80, 40, 0.5)])
def test_short_autocorrelated_its(pre: int, post: int, rho: float) -> None:
    """Monthly and weekly histories, where a plain HAC interval covers 80-88%."""
    runs = int(os.getenv("PRODLIFT_RUNS", "300"))
    rng = np.random.default_rng(42)
    rows = []
    for _ in range(runs):
        y = rng.normal(size=pre + post + 50)
        for t in range(1, len(y)):
            y[t] += rho * y[t - 1]
        frame = pd.DataFrame({"t": range(pre + post), "y": 100 + y[50:]})
        e = series.its(Series(frame, "t", "y", pre))
        rows.append((e.absolute.low <= 0 <= e.absolute.high, e.absolute.value, e.se))
    coverage, bias, se = np.mean(rows, axis=0)
    print("its", pre, post, rho, runs, coverage, bias / se)
    low, high, limit = (0.935, 0.965, 0.1) if runs >= 2000 else (0.91, 0.985, 0.2)
    assert low <= coverage <= high and abs(bias) <= limit * se
