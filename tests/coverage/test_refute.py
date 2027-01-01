import os

import pytest

import prodlift as lift
from prodlift.refute import run


@pytest.mark.parametrize("length", [60, 120])
def test_false_alarm(length):
    n = int(os.environ.get("PRODLIFT_RUNS", "300"))
    failures = 0
    for seed in range(n):
        s = lift.sim.series(n=length, seed=seed).data
        checks = run(lift.series.its(s), s).checks
        assert {c.id for c in checks} == {"placebo_time", "inject", "window", "placebo_outcome"}
        assert all(
            c.status != "skip"
            for c in checks
            if c.id in ("placebo_time", "inject", "window") and c.params.get("reason") != "null"
        )
        failures += any(c.status == "fail" and c.critical for c in checks)
    print(failures, n)
    assert failures <= 0.1 * n
