import os

import numpy as np

import prodlift as lift


def test_regression_coverage() -> None:
    runs = int(os.getenv("PRODLIFT_RUNS", "300"))
    errors = []
    for seed in range(runs):
        p = lift.sim.panel(n=400, periods=6, start=2, effect=0, rho=0.4, seed=seed).data
        estimates = [
            lift.did.twfe(p),
            lift.did.interaction_weighted(p),
            lift.did.etwfe(p),
            lift.did.stacked(p, pre=1, post=2),
            lift.did.lp(p, pre=1, post=2),
        ]
        errors.append([e.absolute.value / e.se for e in estimates])
    c = np.mean(np.abs(errors) <= 1.95996398454, axis=0)
    print(c, np.mean(errors, axis=0))
    lo, hi, bias = (0.915, 0.985, 0.2) if runs < 2000 else (0.935, 0.965, 0.1)
    assert np.all((lo <= c) & (c <= hi))
    assert np.max(np.abs(np.mean(errors, axis=0))) <= bias
