import prodlift as lift
from prodlift.refute import run


def test_exact_rank():
    p = lift.sim.panel(
        n=11, treated=1, periods=12, start=8, staggered=False, effect=100, seed=14
    ).data
    c = run(lift.did.twfe(p), p, ["placebo_units"]).checks[0]
    assert c.statistic == 1 / 11 and c.status == "pass"
