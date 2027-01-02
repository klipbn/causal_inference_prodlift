"""Skewed outcomes in arms of very different size."""

from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest

import prodlift as lift
from prodlift.core.checks import Check
from tests.compare import same

E = lift.experiment


def frame(n: int, share: float, seed: int = 1) -> pd.DataFrame:
    """Two percent of users buy. Every arm and stratum has the same rate."""
    rng = np.random.default_rng(seed)
    i = np.arange(n)
    buys = i % 50 == 0
    treated = rng.permutation(n) < n * share
    return pd.DataFrame(
        {
            "a": treated.astype(int),
            "y": buys * 1.0,
            "visits": 1.0 + i % 3,
            "x": rng.normal(size=n),
            "s": i % 2,
            "seen": treated * (i % 10 > 0),
            "b": (i // 50 % 5 == 0).astype(int),
        }
    )


def trial(d: pd.DataFrame, *metrics: lift.Mean | lift.Ratio, **options: object) -> lift.Trial:
    share = float(d["a"].mean())
    split = {0: 1 - share, 1: share}
    return lift.Trial(d, "a", 0, metrics or (lift.Mean("y", "y"),), expected_split=split, **options)


def skew(e: lift.Effect) -> Check | None:
    return next((c for c in e.checks if c.id == "experiment.skew"), None)


CALLS: dict[str, Callable[[pd.DataFrame], lift.Effect]] = {
    "mean": lambda d: E.mean(trial(d), metric="y"),
    "ratio": lambda d: E.ratio(trial(d, lift.Ratio("r", "y", "visits")), metric="r"),
    "cuped": lambda d: E.cuped(trial(d, lift.Mean("y", "y", ("x",))), metric="y"),
    "cupac": lambda d: E.cupac(trial(d), metric="y", features=["x"]),
    "stratified": lambda d: E.stratified(trial(d, strata="s"), metric="y"),
    "holdout": lambda d: E.holdout(trial(d), metric="y"),
    "cace": lambda d: E.cace(trial(d, exposed="seen"), metric="y"),
    "interaction": lambda d: E.interaction(trial(d), metric="y", other="b"),
    "cannibalization": lambda d: E.cannibalization(
        trial(d.assign(z=d.y * (d.b + 1)), lift.Mean("y", "y"), lift.Mean("z", "z")),
        own="y",
        siblings=["z"],
    )[-1],
}


@pytest.mark.parametrize("name", list(CALLS))
def test_small_arm_of_rare_buyers(name: str) -> None:
    """Two buyers among 100 treated users do not make a normal average."""
    small = CALLS[name](frame(1000, 0.1))
    check = skew(small)
    assert check is not None and check.status == "warn" and check.statistic > 0.3
    units = check.params["units"]
    assert 1000 < units < 40_000 and str(units) in small.summary("ru")
    assert str(units) in small.summary("en")
    # The advertised size is enough, and equal arms need none of it.
    assert skew(CALLS[name](frame(2 * units, 0.1))) is None
    equal = CALLS[name](frame(1000, 0.5))
    assert skew(equal) is None and equal.claim == small.claim


def test_skewness_of_the_adjusted_outcome() -> None:
    """A covariate that explains the large orders leaves a symmetric residual."""
    rng = np.random.default_rng(5)
    d = frame(1000, 0.1)
    d["x"] = (rng.random(1000) < 0.03) * rng.lognormal(3, 1, 1000)
    d["y"] = d.x + rng.normal(size=1000)
    assert skew(E.mean(trial(d), metric="y")) is not None
    assert skew(E.cuped(trial(d, lift.Mean("y", "y", ("x",))), metric="y")) is None


def test_scale_and_constant_outcomes() -> None:
    d = frame(1000, 0.1)
    base = skew(E.mean(trial(d), metric="y"))
    assert base is not None
    for a, b in ((-1.0, 0.0), (1e-9, 0.0), (1e120, 0.0), (1.0, 1e6)):
        moved = skew(E.mean(trial(d.assign(y=a * d.y + b)), metric="y"))
        assert moved is not None and moved.statistic == pytest.approx(base.statistic, rel=1e-6)
    assert skew(E.mean(trial(d.assign(y=0.1)), metric="y")) is None


def test_aggregates_carry_no_skewness() -> None:
    t = trial(frame(1000, 0.1))
    table = lift.Trial(t.aggregates(), "a", 0, t.metrics, expected_split=t.expected_split)
    a, b = E.mean(t, metric="y"), E.mean(table, metric="y")
    assert skew(a) is not None and skew(b) is None
    assert same((a.absolute, a.p_value), (b.absolute, b.p_value))


@pytest.mark.parametrize("share", [0.1, 0.5])
def test_warning_marks_short_intervals(share: float) -> None:
    """A 10/90 split covers about 87% instead of 95%, and every result says so."""
    rng = np.random.default_rng(8)
    a = (np.arange(1000) < 1000 * share).astype(int)
    hits = warned = 0
    for _ in range(400):
        e = E.mean(trial(pd.DataFrame({"a": a, "y": (rng.random(1000) < 0.02) * 1.0})), metric="y")
        hits += e.absolute.low <= 0 <= e.absolute.high
        warned += skew(e) is not None
    print(share, hits / 400, warned / 400)
    if share == 0.5:
        assert hits >= 0.92 * 400 and not warned
    else:
        assert hits <= 0.92 * 400 and warned >= 0.95 * 400
