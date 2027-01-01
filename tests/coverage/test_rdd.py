import os

import numpy as np
import pytest

from prodlift import CrossSection, rdd, sim


@pytest.mark.parametrize("shape", ["linear", "quadratic", "sine"])
@pytest.mark.parametrize("h", ["auto", "cer"])
def test_bandwidth_coverage(shape: str, h: str) -> None:
    runs = int(os.getenv("PRODLIFT_RUNS", "300"))
    estimates = []
    for seed in range(runs):
        frame = sim.threshold(n=2000, effect=0, seed=seed).data.data
        x = frame.x
        frame["y"] -= x * x
        frame["y"] += {"linear": 0, "quadratic": 4 * x * abs(x), "sine": np.sin(4 * x)}[shape]
        estimates.append(rdd.sharp(CrossSection(frame, "y", running="x"), h=h))
    coverage = np.mean([e.absolute.low <= 0 <= e.absolute.high for e in estimates])
    size = np.mean([e.p_value < 0.05 for e in estimates])
    bias = abs(np.mean([e.absolute.value for e in estimates])) / np.mean([e.se for e in estimates])
    print(h, shape, runs, coverage, size, bias)
    lo, hi, cap, limit = (0.935, 0.965, 0.065, 0.1) if runs >= 2000 else (0.91, 0.985, 0.085, 0.2)
    assert lo <= coverage <= hi and size <= cap and bias <= limit
