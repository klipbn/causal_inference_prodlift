import numpy as np
import pandas as pd
import pytest

import prodlift as lift
from tests.compare import same


def panel(y: np.ndarray) -> lift.Panel:
    i, t = np.indices(y.shape)
    df = pd.DataFrame(
        {
            "i": i.flatten(),
            "t": t.flatten(),
            "y": y.flatten(),
            "g": np.where(i.flatten() == 0, 32, 0),
        }
    )
    return lift.Panel(df.dropna(), "i", "t", "y", cohort="g")


def test_two_factors() -> None:
    rng = np.random.default_rng(28)
    f = rng.normal(size=(2, 44))
    f[0, 32:] += 4
    b = rng.normal(size=(40, 2))
    b[0] = [2, -1]
    y = b @ f + rng.normal(scale=0.1, size=(40, 44))
    y[0, 32:] += 3
    r = lift.synth.factor(panel(y))
    print(r.meta["factors"], r.absolute)
    assert r.meta["factors"] == 2
    assert r.absolute.low <= 3 <= r.absolute.high
    diff = y[:, 32:].mean(1) - y[:, :32].mean(1)
    assert abs(diff[0] - diff[1:].mean() - 3) > 2 * diff[1:].std(ddof=1) * np.sqrt(1 + 1 / 39)


def test_holes() -> None:
    rng = np.random.default_rng(7)
    y = rng.uniform(1, 2, (60, 1)) @ rng.uniform(1, 2, (1, 44))
    y[0, 32:] += 3
    y[1:][rng.random(y[1:].shape) < 0.2] = np.nan
    r = lift.synth.robust(panel(y))
    print("missing", np.isnan(y).mean(), r.absolute.value)
    assert abs(r.absolute.value - 3) < 0.3


@pytest.mark.parametrize("name", ["factor", "matrix_completion", "robust", "trop"])
def test_shift(name: str) -> None:
    y = np.random.default_rng(33).normal(size=(7, 35))
    method = getattr(lift.synth, name)
    r = method(panel(y))
    y[0, 32:] += 7
    s = method(panel(y))
    assert s.absolute.value - r.absolute.value == pytest.approx(7)
    assert r.summary("ru") and r.summary("en")
    assert same(lift.rerun(r, panel(y)), s)


@pytest.mark.parametrize("name", ["matrix_completion", "trop"])
def test_additive_staggered(name: str) -> None:
    i, t = np.indices((8, 12))
    g = np.where(i == 0, 6, np.where(i == 1, 9, 0))
    y = 10 * i + t + (t >= g) * np.where(i == 0, 2, np.where(i == 1, 5, 0))
    df = pd.DataFrame({"i": i.ravel(), "t": t.ravel(), "g": g.ravel(), "y": y.ravel()})
    p = lift.Panel(df, "i", "t", "y", cohort="g")
    r = getattr(lift.synth, name)(p)
    assert r.n["cells"] == 9
    assert r.absolute.value == pytest.approx(3, abs=1e-4)


def test_common_shock_without_factors() -> None:
    """Every unit moves with the donors even when no factor is selected."""
    i, t = np.indices((30, 12))
    noise = np.random.default_rng(81).normal(scale=0.01, size=i.shape)
    shock = np.where(t >= 8, 5.0, 0.0) + np.sin(t)
    df = pd.DataFrame({"i": i.ravel(), "t": t.ravel(), "g": np.where(i < 10, 8, 0).ravel()})
    frame = df.assign(y=(i + shock + noise + 2 * ((i < 10) & (t >= 8))).ravel())
    r = lift.synth.factor(lift.Panel(frame, "i", "t", "y", cohort="g"), factors=0)
    assert r.absolute.value == pytest.approx(2, abs=0.02)
    assert r.claim == "causal_if" and "lr.alone" not in {c.id for c in r.checks}
    # Targets on another scale keep their own flat history as the better forecast.
    small = np.where(i < 10, 1e-3 * noise + 2 * (t >= 8), 1e3 * (i + shock + noise))
    r = lift.synth.factor(
        lift.Panel(df.assign(y=small.ravel()), "i", "t", "y", cohort="g"), factors=0
    )
    assert r.absolute.value == pytest.approx(2, abs=0.02)
    # Nothing but the targets' own history is left, so the claim is weaker.
    alone = next(c for c in r.checks if c.id == "lr.alone")
    assert alone.status == "fail" and alone.statistic == 1 and r.claim == "association"
    assert all("100%" in r.summary(lang) for lang in ("en", "ru"))
