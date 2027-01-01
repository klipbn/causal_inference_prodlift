import math
import os

import numpy as np
import pandas as pd

from prodlift import explain

RUNS = int(os.getenv("PRODLIFT_RUNS", "300"))


def test_identity() -> None:
    rng = np.random.default_rng(11)
    worst = 0.0
    for _ in range(RUNS):
        a, b = [
            pd.DataFrame(rng.integers(0, 5, (10, 3)), columns=list("xyz")).assign(g=range(10))
            for _ in range(2)
        ]
        scaled = [frame.assign(x=frame.x * 10**6) for frame in (a, b)]
        change = (b.x * b.y * b.z).sum() - (a.x * a.y * a.z).sum()
        p, q = a.iloc[0, :3].to_dict(), b.iloc[0, :3].to_dict()
        for result, delta in [
            (explain.lmdi(a, b, list("xyz"), "g"), change),
            (explain.lmdi(*scaled, list("xyz"), "g"), change * 10**6),
            (
                explain.shapley(p, q, lambda d: math.prod(d.values())),
                math.prod(q.values()) - math.prod(p.values()),
            ),
            (
                explain.kitagawa(a, b, "g", "x", "y"),
                np.average(b.x, weights=b.y) - np.average(a.x, weights=a.y),
            ),
        ]:
            worst = max(
                worst, abs(result.total - delta), abs(result.table.contribution.sum() - delta)
            )
    print(RUNS, worst)
    assert worst < 1e-9


def test_detection() -> None:
    rng = np.random.default_rng(42)
    hits = false = 0
    for seed in range(RUNS):
        a, b = [
            pd.DataFrame(
                {"g": np.arange(160) % 4, "h": np.arange(160) % 5, "y": rng.normal(size=160)}
            )
            for _ in range(2)
        ]
        false += int(not explain.segments(a, b, ["g", "h"], "y", seed=seed).table.empty)
        b.loc[b.g == 2, "y"] += 1.5
        hits += int("g=2" in explain.segments(a, b, ["g", "h"], "y", seed=seed).table.index)
        if seed == 99:
            print(100, hits, false)
            assert hits >= 90 and false <= 5
    print(RUNS, hits, false)
    assert hits >= 0.9 * RUNS and false <= 0.05 * RUNS
