"""Coverage of group-time inference with estimated nuisance functions."""

import os

import numpy as np

import prodlift as lift


def test_att_gt() -> None:
    runs = int(os.environ.get("PRODLIFT_RUNS", "300"))
    errors = []
    for seed in range(runs):
        panel = lift.sim.panel(n=400, periods=6, start=2, effect=0, rho=0.4, seed=seed).data
        row = []
        for method, kind in (
            ("dr", "simple"),
            ("reg", "simple"),
            ("ipw", "simple"),
            ("dr", "event"),
            ("dr", "group"),
            ("dr", "calendar"),
        ):
            e = lift.did.att_gt(panel, method=method, aggregate=kind)
            assert e.se is not None and e.se > 0
            row.append(e.absolute.value / e.se)
        errors.append(row)
    coverage = np.mean(np.abs(errors) <= 1.959963984540054, axis=0)
    lo, hi, bias = (0.91, 0.985, 0.2) if runs < 2000 else (0.935, 0.965, 0.1)
    print(coverage, np.mean(errors, axis=0))
    assert np.all(
        (coverage >= lo) & (coverage <= hi) & (1 - coverage <= (0.085 if runs < 2000 else 0.065))
    )
    assert np.max(np.abs(np.mean(errors, axis=0))) <= bias
