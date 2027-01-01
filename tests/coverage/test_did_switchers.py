import os

import numpy as np
import pandas as pd

import prodlift as lift


def test_switchers_and_dose() -> None:
    runs = int(os.getenv("PRODLIFT_RUNS", "300"))
    rng = np.random.default_rng(42)
    n = 600
    i, t = np.repeat(np.arange(n), 4), np.tile(np.arange(4), n)
    switch = (i % 2 == 1) & (t >= 2)
    d = (i % 4 >= 2) ^ switch
    dose = (1 + i % 3) * switch
    errors = []
    for _ in range(runs):
        noise = rng.normal(size=len(i))
        df = pd.DataFrame({"i": i, "t": t, "y": noise + 2 * d, "d": d.astype(int), "x": dose})
        panel = lift.Panel(df, "i", "t", "y", treated="d")
        e = lift.did.switchers(panel, horizon=1)
        df["d"] = switch.astype(int)
        df["y"] = noise
        c = lift.did.continuous(lift.Panel(df, "i", "t", "y", treated="d"), dose="x")
        assert e.se and c.se
        event = e.tables["event"]
        errors.append(
            [
                (e.absolute.value - 2) / e.se,
                event.att.iloc[0] / event.se.iloc[0],
                c.absolute.value / c.se,
                *list(c.tables["dose"].att / c.tables["dose"].se),
            ]
        )
    coverage = np.mean(np.abs(errors) <= 1.959963984540054, axis=0)
    bias = np.mean(errors, axis=0)
    print(coverage, bias)
    lo, hi, size, limit = (0.91, 0.985, 0.085, 0.2) if runs < 2000 else (0.935, 0.965, 0.065, 0.1)
    assert np.all((coverage >= lo) & (coverage <= hi))
    assert np.all(np.mean(np.abs(errors)[:, 1:] > 1.959963984540054, axis=0) <= size)
    assert np.max(np.abs(bias)) <= limit
