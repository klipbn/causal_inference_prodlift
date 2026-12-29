import os

import numpy as np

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
    print(f"{runs=} {hit=:.4f} {size=:.4f} {bias=:.5f} {se=:.5f} att_gt={other:.5f}")
    full = runs >= 2000
    assert 0.935 <= hit <= 0.965 if full else 0.91 <= hit <= 0.985
    assert size <= (0.065 if full else 0.085)
    assert abs(bias) <= (0.1 if full else 0.2) * se
    assert se < other
