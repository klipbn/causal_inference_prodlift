import os

import numpy as np
import pandas as pd

from prodlift import CrossSection, Effect
from prodlift.interference import exposure, two_stage

RUNS = int(os.getenv("PRODLIFT_RUNS", "300"))


def verify(name: str, results: list[Effect], truth: float) -> None:
    bias = np.mean([e.absolute.value - truth for e in results])
    se = np.mean([e.se for e in results])
    coverage = np.mean([e.absolute.low <= truth <= e.absolute.high for e in results])
    print(name, truth, "bias", bias, "SE", se, "coverage", coverage)
    full = RUNS >= 2000
    lo, hi = (0.935, 0.965) if full else (0.91, 0.985)
    assert lo <= coverage <= hi
    assert abs(bias) <= se * (0.1 if full else 0.2)
    if truth == 0:
        assert 1 - coverage <= (0.065 if full else 0.085)


def test_exposure() -> None:
    rng = np.random.default_rng(67)
    n = 1200
    peer = np.arange(n) ^ 1
    graph = peer[:, None].tolist()

    def contact(z: int, neighbors: tuple[int, ...]) -> int:
        return z if neighbors[0] == z else -1

    for direct, spill in [(1, 2), (1, 0), (0, 0)]:
        results = []
        naive = []
        for _ in range(RUNS):
            z = rng.integers(2, size=n)
            y = rng.normal(size=n) + direct * z + spill * z[peer]
            cs = CrossSection(pd.DataFrame({"y": y, "z": z}), "y", "z")
            results.append(exposure(cs, graph, contact, 0.5))
            naive.append(y[z == 1].mean() - y[z == 0].mean())
        print("ordinary", np.mean(naive))
        assert abs(np.mean(naive) - direct) < 0.02
        verify("network", results, direct + spill)


def test_two_stage() -> None:
    rng = np.random.default_rng(71)
    g = np.repeat(np.arange(200), 8)
    for d, b in [(2, 4), (0, 0)]:
        tables = []
        for _ in range(RUNS):
            s = rng.permutation(np.tile([0.25, 0.75], 100))[g]
            z = (rng.random(len(g)).reshape(-1, 8).argsort().ravel() < 8 * s).astype(int)
            y = rng.normal(size=200)[g] + rng.normal(size=len(g)) + d * z + b * s
            cs = CrossSection(pd.DataFrame({"y": y, "z": z, "s": s, "g": g}), "y", "z", cluster="g")
            tables.append(two_stage(cs, "s"))
        for i, truth in enumerate([d, b / 2, d + b / 2, (b + d) / 2]):
            verify(tables[0][i].estimand, [t[i] for t in tables], truth)
