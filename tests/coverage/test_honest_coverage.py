import os

import numpy as np
import pandas as pd

import prodlift as lift
from prodlift.core.effect import Effect, Interval


def test_honest_coverage() -> None:
    n = int(os.getenv("PRODLIFT_RUNS", "300"))
    for kind in ("relative", "smoothness"):
        hits = 0
        for y in np.random.default_rng(43).normal(size=(n, 2)):
            path = pd.DataFrame({"event": [-2, 0], "att": y})
            e = Effect(
                "did.twfe",
                "y",
                "ATT",
                Interval(0, -1, 1),
                tables={"event": path},
                meta={"base": "universal"},
                influence=np.eye(2) * 2,
            )
            hits += lift.did.honest(e, kind=kind, m=(0,)).breakdown == 0
        print(kind, hits, n)
        low, high = (0.935, 0.965) if n >= 2000 else (0.91, 0.985)
        assert low <= hits / n <= high
