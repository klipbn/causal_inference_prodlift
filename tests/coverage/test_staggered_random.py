import os

import numpy as np
import pandas as pd
import pytest

import prodlift as lift


def test_random_rollout() -> None:
    runs = int(os.environ.get("PRODLIFT_RUNS", "300"))
    rows = []
    for seed in range(runs):
        panel = lift.sim.panel(600, 10, start=4, effect=0, rho=0.7, seed=seed).data
        e = lift.did.staggered_random(panel)
        rows.append(
            (
                e.absolute.low <= 0 <= e.absolute.high,
                e.p_value < 0.05,
                e.absolute.value,
                e.se,
                lift.did.att_gt(panel).se,
            )
        )
    hit, size, bias, se, other = np.mean(rows, axis=0)
    print(runs, hit, size, bias, se, other)
    full = runs >= 2000
    assert 0.935 <= hit <= 0.965 if full else 0.91 <= hit <= 0.985
    assert size <= (0.065 if full else 0.085)
    assert abs(bias) <= (0.1 if full else 0.2) * se
    assert se < other


@pytest.mark.parametrize("size", [8, 16])
def test_short_waves(size: int) -> None:
    """Waves of a few cities, where the fitted adjustment adds its own noise."""
    runs = int(os.environ.get("PRODLIFT_RUNS", "300"))
    rows = []
    for seed in range(runs):
        rng = np.random.default_rng([seed, size])
        start = rng.permutation(np.repeat([5, 6, 7, 99], size))
        unit, time = np.indices((4 * size, 10)).reshape(2, -1)
        y = rng.normal(size=4 * size)[unit] + 0.1 * time + rng.normal(size=len(unit))
        frame = pd.DataFrame({"i": unit, "t": time, "y": y, "d": (time >= start[unit]) * 1})
        e = lift.did.staggered_random(lift.Panel(frame, "i", "t", "y", treated="d"))
        rows.append((e.absolute.low <= 0 <= e.absolute.high, e.absolute.value, e.se))
    hit, bias, se = np.mean(rows, axis=0)
    print(runs, hit, bias, se)
    full = runs >= 2000
    assert 0.935 <= hit <= 0.965 if full else 0.91 <= hit <= 0.985
    assert abs(bias) <= (0.1 if full else 0.2) * se
