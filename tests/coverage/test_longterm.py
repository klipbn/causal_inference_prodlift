import os

import numpy as np
import pandas as pd

from prodlift import Mean, Trial
from prodlift.longterm import ppi, surrogate_index


def test_longterm() -> None:
    runs = int(os.getenv("PRODLIFT_RUNS", "300"))
    rng = np.random.default_rng(11)
    rows = []
    n = 1600
    a = np.repeat([0, 1], n // 2)
    m = np.arange(n) % 4 == 0
    for _ in range(runs):
        s = rng.normal(size=n) + 0.3 * a
        y = 2 * s + rng.normal(size=n)
        h = rng.normal(size=n)
        history = pd.DataFrame({"s": h, "y": 2 * h + rng.normal(size=n)})
        trial = Trial(
            pd.DataFrame({"a": a, "s": s, "y": y + a, "m": m, "z": rng.normal(size=n)}),
            "a",
            0,
            (Mean("s", "s"),),
        )
        baseline = sum((y[m & (a == i)]).var(ddof=1) / (m.sum() / 2) for i in range(2)) ** 0.5
        for key, truth in [("s", 1.6), ("z", 1.6), ("index", 0.6)]:
            r = (
                surrogate_index(trial, history=history, surrogates=["s"], outcome="y")
                if key == "index"
                else ppi(trial, metric="y", surrogates=[key], labeled="m")
            )
            rows.append(
                (
                    key,
                    r.absolute.value - truth,
                    r.se,
                    r.absolute.low <= truth <= r.absolute.high,
                    r.se / baseline,
                )
            )
    stats = (
        pd.DataFrame(rows, columns=["key", "bias", "se", "coverage", "ratio"]).groupby("key").mean()
    )
    print(runs, stats)
    assert (stats.bias.abs() <= stats.se * (0.2 if runs < 2000 else 0.1)).all()
    assert stats.coverage.between(*((0.91, 0.985) if runs < 2000 else (0.935, 0.965))).all()
    assert stats.loc["s", "ratio"] <= 0.8
    assert stats.loc["z", "ratio"] <= 1
