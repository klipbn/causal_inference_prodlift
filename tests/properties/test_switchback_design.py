from prodlift import sim, switchback


def test_independent_assignments_help():
    history = sim.panel(n=12, effect=0).data
    a, b = [switchback.design(t, 12, 0, history) for t in (40, 80)]
    assert abs(a.mde / b.mde - 2**0.5) < 1e-10
