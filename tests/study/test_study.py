import prodlift as lift


def test_protocol() -> None:
    p = lift.sim.panel(16, 7, start=4, treated=4, staggered=False).data
    s = lift.Study(
        p, question="Change?", assignment="staged", lang="ru", decision=lift.Decision(2, 5)
    )
    d = s.declare("did.att_gt", robustness=["did.imputation"])
    assert d.start == 4 and d.source == p.cohort
    s.data = lift.sim.panel(16, 7, start=4, treated=4, seed=4, staggered=False).data
    r = s.run()
    assert not r.exploratory and r.money is not None and len(r.robustness) == 1
    c = next(c for c in r.effect.checks if c.id == "journal.changed")
    assert c.status == "warn" and all(
        x in c.text("ru") for x in (p.fingerprint(), s.data.fingerprint())
    )
    s.explore("did.att_gt", control="not_yet")
    assert s.journal.specifications == 2
    s.explore("did.att_gt", control="never")
    assert s.journal.specifications == 3
    assert s.verify(s.journal, s.data).status == "pass"
    assert s.journal.events[-1]["event"] == "explore"


def test_excluded() -> None:
    p = lift.sim.panel(14, 7, start=4, treated=1, staggered=False).data
    s = lift.Study(p, question="Change?", assignment="single_event")
    reason = s.plan().table.set_index("method").loc["synth.sc", "reason"]
    s.declare("synth.sc")
    e = s.run().effect
    assert e.claim == lift.Claim.ASSOCIATION
    assert any(c.critical and c.status == "fail" and reason in c.text() for c in e.checks)


def test_undeclared() -> None:
    p = lift.sim.panel(24, 6, start=4, treated=10, staggered=False).data
    s = lift.Study(p, question="Change?", assignment="staged")
    r = s.run()
    assert r.exploratory and r.protocol is None
    assert s.journal.specifications == 1
    report = s.refute(["placebo_time"])
    assert report.checks and s.journal.events[-1]["event"] == "refute"


def test_weighted_forecast_and_scaling() -> None:
    import pandas as pd
    import pytest

    # Equal pre-trends. Post-launch changes 0 and 4 with weights 1 and 3.
    df = pd.DataFrame(
        {
            "unit": [0] * 8 + [1] * 8,
            "t": list(range(8)) * 2,
            "y": [0] * 14 + [4, 4],
            "w": [1] * 8 + [3] * 8,
            "g": [6] * 16,
        }
    )
    for scale in (1, 10):
        p = lift.Panel(df.assign(w=df.w * scale), "unit", "t", "y", cohort="g", weight="w")
        s = lift.Study(p, question="Change?", assignment="staged")
        e = s.run().effect
        assert e.claim == lift.Claim.FORECAST
        assert e.absolute.value == pytest.approx(3.0)


def test_late_declaration() -> None:
    p = lift.sim.panel(16, 4, start=2, treated=4, staggered=False).data
    s = lift.Study(p, question="Change?", assignment="staged")
    s.explore("did.att_gt")
    assert not s.declare("did.att_gt").before_run
    assert s.run().exploratory
    assert s.journal.specifications == 1


def test_treated_provenance_and_russian_reason() -> None:
    from dataclasses import replace

    p = lift.sim.panel(16, 6, start=4, treated=1, staggered=False).data
    s = lift.Study(
        replace(p, cohort=None, treated="d"), question="Изменение?", assignment="staged", lang="ru"
    )
    d = s.declare("did.att_gt")
    assert d.source == "d" and d.start == 4
    r = s.run()
    reason = r.plan.table.set_index("method").loc["did.att_gt", "reason"]
    assert "единице" in reason and any(
        c.critical and c.status == "fail" and reason in c.text("ru") for c in r.effect.checks
    )


def test_refutation_updates_decision() -> None:
    p = lift.sim.panel(
        20, 12, start=8, treated=10, staggered=False, anticipation=2, effect=100
    ).data
    s = lift.Study(p, question="Change?", assignment="staged", decision=lift.Decision(1, 1))
    s.declare("did.twfe")
    s.run()
    report = s.refute(["placebo_time"])
    assert report.checks[0].critical and report.checks[0].status == "fail"
    assert report.checks[0] in s.result.effect.checks
    assert s.result.verdict.code == "no_claim"
