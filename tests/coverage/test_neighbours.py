import os
from dataclasses import replace

import numpy as np
import pandas as pd

import prodlift as lift


def test_net_coverage() -> None:
    runs = int(os.environ.get("PRODLIFT_RUNS", "300"))
    i = np.arange(400)
    treated = i < 200
    d = pd.DataFrame({"i": i, "t": 1, "g": 2 * treated, "y": 100, "b": 100})
    stats = []
    rejected = []
    for seed in range(runs):
        rng = np.random.default_rng(seed)
        x, z = rng.normal(size=(2, len(i)))
        post = d.assign(t=2, y=100 + 10 * treated + x, b=100 - 6 * treated - 0.8 * x + z)
        p = lift.Panel(
            pd.concat([d, post], ignore_index=True), "i", "t", "y", cohort="g", related=("b",)
        )
        s = lift.Study(p, question="Net?", assignment="staged", primary="did.two_by_two")
        e = s.run().neighbours[-1]
        stats.append((e.absolute.low <= 4 <= e.absolute.high, e.absolute.value - 4, e.se))
        # Under the null the neighbour offsets the entire gain.
        null = post.assign(b=100 - 10 * treated - 0.8 * x + rng.normal(size=len(i)))
        s.data = replace(p, data=pd.concat([d, null], ignore_index=True))
        rejected.append(s.run().neighbours[-1].p_value < 0.05)
    coverage, bias, se = np.mean(stats, axis=0)
    print(coverage, np.mean(rejected), bias / se)
    lo, hi, size, limit = (0.91, 0.985, 0.085, 0.2) if runs < 2000 else (0.935, 0.965, 0.065, 0.1)
    assert lo <= coverage <= hi and np.mean(rejected) <= size + 1e-15 and abs(bias) <= limit * se
