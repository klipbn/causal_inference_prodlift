import os

import numpy as np
import pytest
from scipy.stats import norm

from prodlift import sim, switchback


def test_switchback_power():
    runs = int(os.environ.get("PRODLIFT_RUNS", "300"))
    history = sim.panel(40, 240, carryover=2, effect=0, seed=12345).data
    plan = switchback.design(60, 40, 2, history)
    d = plan.schedule
    valid = (d[:, 2:] == d[:, 1:-1]) & (d[:, 2:] == d[:, :-2])
    x = d[:, 2:]
    contrast = valid * (x - (x * valid).sum(1, keepdims=True) / valid.sum(1, keepdims=True))
    estimates = []
    for seed in range(runs):
        y = sim.panel(40, 60, carryover=2, effect=0, seed=seed).data.arrays().Y
        # Replay the planned treatment with two periods of persistence.
        active = d | np.pad(d[:, :-1], ((0, 0), (1, 0))) | np.pad(d[:, :-2], ((0, 0), (2, 0)))
        observed = y + plan.mde * active - 0.1 * np.arange(60)
        estimates.append((contrast * observed[:, 2:]).sum() / (contrast * x).sum())
    errors = np.asarray(estimates) - plan.mde
    z = norm.ppf(0.975)
    se = plan.mde / (z + norm.ppf(0.8))
    empirical = np.std(errors, ddof=1) * (z + norm.ppf(0.8))
    size = np.mean(abs(errors) > z * se)
    power = np.mean(abs(np.asarray(estimates)) > z * se)
    print(runs, plan.mde, empirical, 1 - size, size, power, errors.mean() / se)
    assert plan.mde == pytest.approx(empirical, rel=0.1)
    assert (0.935 if runs >= 2000 else 0.915) <= 1 - size <= (0.965 if runs >= 2000 else 0.985)
    assert abs(errors.mean() / se) <= (0.1 if runs >= 2000 else 0.2)
    assert abs(power - 0.8) < 0.08
