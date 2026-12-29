import os

import numpy as np
import pandas as pd
import pytest

from prodlift import Panel, switchback


@pytest.mark.parametrize("assignment", ["random", "balanced"])
def test_switchback_randomization(assignment):
    runs = int(os.getenv("PRODLIFT_RUNS", "300"))
    rng = np.random.default_rng(313)
    rejects = np.zeros(4)
    for seed in range(runs):
        plan = switchback.design(60, 6, 1, n_blocks=12, assignment=assignment, seed=seed)
        d = plan.schedule.astype(float)
        noise = rng.normal(size=d.shape)
        lag = np.pad(d, ((0, 0), (2, 0)))
        regular = noise + d + lag[:, 1:-1]
        df = pd.DataFrame(
            {"i": np.repeat(range(6), 60), "t": np.tile(range(60), 6), "d": d.ravel()}
        )
        for j, (null, y) in enumerate(
            [
                ("effect", noise),
                ("carryover", regular),
                ("anticipation", regular + lag[:, :-2]),
                ("carryover", regular + lag[:, :-2]),
            ]
        ):
            baseline = pd.DataFrame({"i": range(6), "t": -1, "d": 0.0, "y": 0.0})
            panel = Panel(
                pd.concat([baseline, df.assign(y=y.ravel())], ignore_index=True),
                "i",
                "t",
                "y",
                treated="d",
            )
            check = switchback.randomization_test(
                panel, plan, 1, draws=399, null=null, seed=seed + 10000
            )
            rejects[j] += check.statistic <= 0.05
    rates = rejects / runs
    print(assignment, runs, rates)
    assert max(rates[:3]) <= 0.065 and rates[3] > 0.5
