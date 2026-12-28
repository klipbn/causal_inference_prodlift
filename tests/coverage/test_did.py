"""Monte Carlo calibration under a zero population ATT, including random slopes."""

import os

import numpy as np
import pandas as pd
import pytest

import prodlift as lift


def estimates(rng: np.random.Generator, scenario: str) -> list[lift.Effect]:
    n = 240
    i, t = np.repeat(np.arange(n), 6), np.tile(np.arange(6), n)
    g = np.choose(i % 3, [0, 2, 2 if scenario == "single" else 4])
    d = (g > 0) & (t >= g)
    c = i // 16 if scenario == "small" else i
    noise = rng.normal(size=(n, 6))
    if scenario == "ar":
        for k in range(1, 6):
            noise[:, k] += 0.7 * noise[:, k - 1]
    y = 10 + noise[i, t]
    if scenario == "small":
        y += rng.normal(size=(15, 6))[c, t]
    if scenario == "heterogeneous":
        y += d * rng.normal(size=n)[i] * (1 + t - g)
    df = pd.DataFrame(
        {
            "i": i,
            "t": t,
            "d": d.astype(int),
            "y": y,
            "c": c,
            "x": d * (1 + i // 3 % 3),
            "a": i // 3 % 2,
        }
    )
    p = lift.Panel(df, "i", "t", "y", treated="d", cluster="c")
    # First adoption versus units untreated through that date.
    pair = lift.Panel(df[df.t.isin([1, 2])], "i", "t", "y", treated="d", cluster="c")
    return [
        lift.did.two_by_two(pair),
        lift.did.triple(pair, eligible="a"),
        lift.did.continuous(pair, dose="x"),
        lift.did.att_gt(p),
        lift.did.imputation(p),
        lift.did.interaction_weighted(p),
        lift.did.etwfe(p),
        lift.did.twfe(p),
        lift.did.stacked(p, pre=2, post=1),
        lift.did.lp(p, pre=2, post=1),
        lift.did.switchers(p),
    ]


@pytest.mark.parametrize("scenario", ["single", "staged", "heterogeneous", "ar", "small"])
def test_did(scenario: str) -> None:
    runs = int(os.environ.get("PRODLIFT_RUNS", "300"))
    rng = np.random.default_rng(42)
    rows = []
    for _ in range(runs):
        for e in estimates(rng, scenario):
            assert e.se and e.se > 0 and e.p_value is not None
            rows.append(
                {
                    "method": e.method,
                    "hit": e.absolute.low <= 0 <= e.absolute.high,
                    "reject": e.p_value < 0.05,
                    "error": e.absolute.value,
                    "se": e.se,
                }
            )
    stats = pd.DataFrame(rows).groupby("method").mean()
    stats["bias"] = stats.error / stats.se
    print(scenario, stats.to_string(), flush=True)
    lo, hi, size, bias = (0.91, 0.985, 0.085, 0.2) if runs < 2000 else (0.935, 0.965, 0.065, 0.1)
    assert (
        stats.hit.between(lo, hi).all()
        and (stats.reject <= size).all()
        and (stats.bias.abs() <= bias).all()
    )
