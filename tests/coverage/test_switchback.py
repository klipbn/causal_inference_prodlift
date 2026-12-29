import os

import numpy as np
import pandas as pd
import pytest

from prodlift import Panel, switchback


@pytest.mark.parametrize("blocks", [20, 200])
@pytest.mark.parametrize("method", ["regression", "ht"])
def test_switchback_effect(blocks, method):
    runs = int(os.getenv("PRODLIFT_RUNS", "300"))
    rng = np.random.default_rng(77)
    n = blocks * 5
    errors = []
    for seed in range(runs):
        plan = switchback.design(n, 1, 2, n_blocks=blocks, seed=seed)
        d = plan.schedule[0] ^ plan.schedule[0, 0]
        active = np.maximum.reduce([np.roll(d, j) for j in range(3)])
        noise = rng.normal(size=n)
        y = active.astype(float) + noise + 0.35 * np.roll(noise, 1)
        p = Panel(pd.DataFrame({"i": 0, "t": range(n), "d": d, "y": y}), "i", "t", "y", treated="d")
        for truth in (1, 0):
            if not truth:
                p = Panel(p.data.assign(y=y - active), "i", "t", "y", treated="d")
            e = switchback.effect(
                p, 2, method, starts=plan.starts, assignment="balanced", seed=seed + 4000, draws=399
            )
            assert e.inference == ("permutation" if blocks < 30 else "HAC")
            errors.append(
                (e.absolute.value - truth, e.se, e.absolute.low <= truth <= e.absolute.high)
            )
    a = np.array(errors).reshape(runs, 2, 3)
    cov = a[:, 0, 2].mean()
    size = 1 - a[:, 1, 2].mean()
    bias = abs(a[:, 0, 0].mean()) / a[:, 0, 1].mean()
    print(blocks, method, cov, size, bias)
    assert (
        (0.935 <= cov <= 0.965 and size <= 0.065 and bias <= 0.1)
        if runs >= 2000
        else (0.91 <= cov <= 0.985 and size <= 0.085 and bias <= 0.2)
    )
