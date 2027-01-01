import os

import numpy as np

from prodlift import rdd, sim


def test_sharp_null() -> None:
    runs = int(os.getenv("PRODLIFT_RUNS", "300"))
    results = [rdd.sharp(sim.threshold(effect=0, seed=i).data, h=0.45, b=0.75) for i in range(runs)]
    coverage = np.mean([e.absolute.low <= 0 <= e.absolute.high for e in results])
    size = np.mean([e.p_value < 0.05 for e in results])
    bias = abs(np.mean([e.absolute.value for e in results])) / np.mean([e.se for e in results])
    print(runs, coverage, size, bias)
    lo, hi, cap, limit = (0.935, 0.965, 0.065, 0.1) if runs >= 2000 else (0.91, 0.985, 0.085, 0.2)
    assert lo <= coverage <= hi and size <= cap and bias <= limit
