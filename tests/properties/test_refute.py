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


def test_short_its_early_shift():
    from dataclasses import replace

    s = lift.sim.series(n=60, seed=6).data
    shifted = replace(s, data=s.data.assign(y=s.data.y + 20 * (s.data.t >= 15)))
    for data, critical in [(s, False), (shifted, True)]:
        checks = run(lift.series.its(data), data, ["placebo_time", "inject"]).checks
        assert all(c.status == "fail" and c.critical == critical for c in checks)
