from dataclasses import replace

import numpy as np
import pandas as pd

import prodlift as lift
from prodlift.refute import run


def sample(early=False, odd=False):
    i, t = np.indices((20, 12)).reshape(2, -1)
    d = (i < 10) & (t >= 8)
    y = 10.0 + 3 * d + 4 * (early & (i < 10) & (t >= 6))
    if odd:
        y += 5 * ((i > 10) & (t >= 8))
    return lift.Panel(
        pd.DataFrame(
            {
                "i": i,
                "t": t,
                "y": y,
                "d": d.astype(int),
                "dummy": 2.0 * d,
                "w": np.where(i == 10, 1000.0, 1.0),
            }
        ),
        "i",
        "t",
        "y",
        treated="d",
        weight="w" if odd else None,
    )


def test_traps():
    for name, p in [
        ("placebo_time", sample(True)),
        ("leave_one_out", sample(odd=True)),
        ("placebo_outcome", sample()),
    ]:
        e = lift.did.twfe(p)
        c = run(e, p, [name], placebo_outcome="dummy").checks[0]
        assert c.status == "fail" and c.critical, (name, e.absolute, c)


def test_null():
    p = sample()
    e = lift.did.twfe(p)
    report = run(
        replace(e, absolute=lift.Interval(0, -1, 1)),
        p,
        ["window", "leave_one_out", "placebo_units", "placebo_outcome"],
    )
    assert len(report.checks) == 4
    for c in report.checks:
        assert c.status == "skip" and c.params["reason"]
        assert c.text("en") != c.text("ru")


def test_noise():
    p = lift.sim.panel(n=100, periods=6, start=4, seed=17).data
    e = lift.did.att_gt(p)
    a = run(e, p, ["noise_covariate"])
    assert a == run(e, p, ["noise_covariate"])
    assert a.checks[0].statistic is not None


def test_window():
    p = sample()
    p = replace(p, data=p.data.assign(y=p.data.y + 20 * p.data.d * (p.data.t == 11) - 4 * p.data.d))
    assert run(lift.did.twfe(p), p, ["window"]).checks[0].status == "fail"


def test_small_donor_pool():
    p = sample()
    p = replace(p, data=p.data[p.data.i < 14])
    c = run(lift.did.twfe(p), p, ["placebo_units"]).checks[0]
    assert c.status == "fail" and c.statistic == 0.2


def test_injected_shift_misses_early_launch():
    p = sample(True)
    c = run(lift.did.twfe(p, level=0.9), p, ["inject"]).checks[0]
    assert c.params["level"] == 0.95 and c.status == "fail"


def test_noise_threshold():
    p = lift.sim.panel(n=50, periods=6, start=4, seed=17).data
    e = lift.did.att_gt(p)
    c = run(e, p, ["noise_covariate"]).checks[0]
    assert c.threshold == 0.5 * e.se and c.statistic > 0
    assert (c.status == "fail") == (c.statistic > c.threshold)
