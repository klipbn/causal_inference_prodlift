import prodlift as lift
from prodlift.refute import run


def test_inject_history():
    s = lift.sim.series(seed=21).data
    key = s.fingerprint()
    e = lift.series.its(s)
    c = run(e, s, ["inject"]).checks[0]
    assert c.status == "pass" and c.threshold != 0
    assert s.fingerprint() == key
    assert run(e, s, ["placebo_units"]).checks[0].status == "skip"
