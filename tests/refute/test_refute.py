from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

import prodlift as lift
from prodlift.refute import run
from tests.compare import same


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
    assert same(a, run(e, p, ["noise_covariate"]))
    assert a.checks[0].statistic is not None


def test_window():
    p = sample()
    p = replace(p, data=p.data.assign(y=p.data.y + 20 * p.data.d * (p.data.t == 11) - 4 * p.data.d))
    assert run(lift.did.twfe(p), p, ["window"]).checks[0].status == "fail"


def test_small_donor_pool():
    p = sample()
    p = replace(p, data=p.data[p.data.i < 14])
    c = run(lift.did.twfe(p), p, ["placebo_units"]).checks[0]
    assert c.status == "warn" and c.statistic == 0.2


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


def test_single_donor_rank_needs_enough_donors():
    p = sample()
    limits = {}
    for donors in (4, 8, 9, 10):
        q = replace(p, data=p.data[p.data.i < 10 + donors])
        c = run(lift.did.twfe(q), q, ["placebo_units"]).checks[0]
        limits[donors] = c.status
        if donors < 9:
            # The largest effect possible still cannot reach the threshold.
            assert c.params["min_p"] == c.statistic == 1 / (1 + donors)
            assert "11%" not in c.text("en") and c.text("en") != c.text("ru")
            assert f"{c.statistic:.4g}" in c.text("en")
    assert limits == {4: "warn", 8: "warn", 9: "pass", 10: "pass"}


def test_donor_with_a_larger_change_still_fails():
    p = sample()
    p = replace(p, data=p.data[p.data.i < 14])
    jump = 20 * ((p.data.i == 10) & (p.data.t >= 8))
    p = replace(p, data=p.data.assign(y=p.data.y + jump))
    e = replace(lift.did.twfe(p), absolute=lift.Interval(3, 2, 4))
    c = run(e, p, ["placebo_units"]).checks[0]
    assert c.status == "fail" and c.statistic > 0.2


def test_skipped_check_keeps_its_reason_after_json():
    p = sample()
    e = lift.did.twfe(p)
    e = e.with_checks(*run(e, p, ["placebo_outcome"]).checks)
    restored = lift.Effect.from_json(e.to_json())
    for lang in ("en", "ru"):
        assert restored.checks[-1].text(lang) == e.checks[-1].text(lang)
    assert "skipped" in restored.checks[-1].text("en")


def geo(shift: float):
    rng = np.random.default_rng(3)
    frame = pd.DataFrame([(i, t) for i in range(16) for t in range(40)], columns=["i", "t"])
    common = rng.normal(size=40).cumsum()
    frame["y"] = 50 + frame.i + common[frame.t] + rng.normal(size=len(frame))
    frame["d"] = ((frame.i < 3) & (frame.t >= 30)).astype(int)
    # An earlier unrelated shift that a placebo date must detect.
    frame["y"] += shift * ((frame.i < 3) & (frame.t >= 15) & (frame.t < 30)) + 6 * frame.d
    return lift.Panel(frame, "i", "t", "y", treated="d")


def test_geo_placebo_is_judged_at_the_adjusted_level():
    for shift, status in ((0, "pass"), (20, "fail")):
        p = geo(shift)
        e = lift.geo.lift(p, params={"level": 0.9})
        checks = run(e, p, ["placebo_time", "inject"]).checks
        assert checks[0].status == status, checks
        assert all(c.status != "skip" and c.params["level"] > 0 for c in checks)


def test_result_without_an_interval_says_so():
    p = geo(0)
    p = replace(p, data=p.data[~p.data.i.isin([1, 2])])
    e = lift.synth.sc(p)
    assert np.isnan([e.absolute.low, e.absolute.high]).all()
    checks = run(e, p, ["placebo_time", "inject"]).checks
    assert {(c.status, c.params["reason"]) for c in checks} == {("skip", "interval")}


@pytest.mark.parametrize("tests", [None, *[[name] for name in lift.refute.tests._ALL]])
def test_plain_table_has_no_design_to_test(tests):
    frame = pd.DataFrame({"y": [0.0, 1, 2], "d": [0, 1, 1]})
    e = lift.Effect("bridge.pyfixest.feols", "y", "coefficient", lift.Interval(1, 0.5, 1.5))
    checks = run(e, frame, tests, placebo_outcome="d").checks
    assert {(c.status, c.params["reason"]) for c in checks} == {("skip", "unsupported")}
