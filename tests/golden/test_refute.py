import prodlift as lift
from prodlift.refute import run


def test_exact_rank():
    p = lift.sim.panel(
        n=11, treated=1, periods=12, start=8, staggered=False, effect=100, seed=14
    ).data
    c = run(lift.did.twfe(p), p, ["placebo_units"]).checks[0]
    expected = 1 / 11
    print(c.statistic, expected)
    assert c.statistic == expected and c.status == "pass"


def test_short_its_confirmation():
    """Bound the placebo interval from below by the hand-computed independent one."""
    import numpy as np
    from scipy.stats import t

    s = lift.sim.series(n=60, seed=6).data
    c = run(lift.series.its(s), s).checks[0]
    time = np.arange(30)
    post = time >= 15
    x = np.c_[np.ones(30), time, post, post * (time - 15)]
    y = s.data.y.to_numpy()[:30]
    b = np.linalg.lstsq(x, y, rcond=None)[0]
    a = np.array([0, 0, 1, 7])
    variance = np.sum((y - x @ b) ** 2) / 26 * (a @ np.linalg.inv(x.T @ x) @ a)
    expected = a @ b - t.ppf(0.975, 26) * np.sqrt(variance)
    print(c.params["low"], expected)
    # No effect precedes the launch, so noise alone must not raise an alarm.
    assert c.params["low"] <= expected + 1e-9 and c.params["low"] < 0
    assert c.status == "pass"
