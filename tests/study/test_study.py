import pytest

import prodlift as lift
from tests.compare import same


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


def test_declared_history_and_report() -> None:
    p = lift.sim.panel(24, 16, start=12, treated=1, staggered=False, seed=2).data
    s = lift.Study(p, question="?", assignment="single_event", lang="en")
    name = "synth.sdid"
    default = s.plan()
    params = {"unit_weights": False, "time_weights": False}
    expected = lift.design.backtest(
        p, name, 4, min_pre=5, max_runs=10, effects=(0, 0.05), params=params
    )
    assert expected.size == 0.2
    s.declare(name, **params)
    result = s.run()
    row = result.plan.table.set_index("method").loc[name]
    assert row["size"] == expected.size and row.runs == 10
    assert row.status == "possible" and result.plan.recommended != name
    assert any(c.id == "study.size" and c.statistic == 0.2 for c in result.effect.checks)
    assert "Historical false positive rate (10 runs) · 0.2" in s.report()
    assert default.table.set_index("method").loc[name, "size"] == 0
    assert s.plan().table.equals(default.table)


def test_history_reuses_default_and_forwards_options(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import Mock

    from prodlift.core import registry

    p = lift.sim.panel(24, 10, start=7, treated=1, staggered=False).data
    s = lift.Study(p, question="?", assignment="single_event")
    name = "synth.sdid"
    plan = s.plan()
    spy = Mock(wraps=registry._functions["design.backtest"])
    monkeypatch.setitem(registry._functions, "design.backtest", spy)
    assert s.run().effect.method == plan.recommended
    s.declare(name)
    s.run()
    spy.assert_not_called()
    s.declare(name, seed=37, level=0.91)
    s.run()
    s.run()
    spy.assert_called_once()
    assert spy.call_args.args[1] == name
    assert spy.call_args.kwargs["params"] == {"seed": 37, "level": 0.91}


def test_declared_history_without_resolvable_test() -> None:
    import pandas as pd

    p = lift.sim.panel(12, 9, start=6, treated=1, staggered=False).data
    s = lift.Study(p, question="?", assignment="single_event")
    s.declare("synth.sdid", inference="placebo")
    result = s.run()
    row = result.plan.table.set_index("method").loc["synth.sdid"]
    assert row.runs == 10 and pd.isna(row["size"]) and pd.isna(row.mde)
    assert row.reason_key == "unavailable" and result.plan.recommended != "synth.sdid"
    assert any(c.id == "study.unavailable" for c in result.effect.checks)


def test_protocol_snapshot_and_redeclaration() -> None:
    p = lift.sim.panel(24, 16, start=12, treated=1, staggered=False, seed=2).data
    s = lift.Study(p, question="?", assignment="single_event", lang="en")
    name = "synth.sdid"
    weighted = {"unit_weights": True, "time_weights": True}
    plain = {"unit_weights": False, "time_weights": False}
    declared = s.declare(name, **weighted)
    first = s.run()
    declared.params.update(plain)
    first.protocol.params.update(plain)
    s.protocol.params.update(plain)
    assert s.protocol.params == weighted
    assert s.result.protocol.params == weighted
    again = s.run()
    assert again.protocol.before_run and not again.exploratory
    assert same(again.effect.absolute, first.effect.absolute)
    row = again.plan.table.set_index("method").loc[name]
    assert row["size"] == 0 and row.status == "eligible"
    assert not any(c.id == "study.size" for c in again.effect.checks)

    assert not s.declare(name, **plain).before_run
    changed = s.run()
    assert changed.exploratory and not changed.protocol.before_run
    row = changed.plan.table.set_index("method").loc[name]
    assert row["size"] == 0.2 and row.status == "possible"
    assert any(c.id == "study.size" for c in changed.effect.checks)
    assert "Historical false positive rate (10 runs) · 0.2" in s.report()


def test_nested_declaration_snapshot() -> None:
    p = lift.sim.panel(16, 7, start=4, treated=4, staggered=False).data
    s = lift.Study(p, question="?", assignment="staged")
    options = {"groups": [1, 2]}
    declared = s.declare("geo.lift", params=options)
    options["groups"].append(3)
    declared.params["params"]["groups"].append(4)
    s.protocol.params["params"]["groups"].append(5)
    assert s.protocol.params["params"]["groups"] == [1, 2]


@pytest.mark.parametrize("source", ["run", "result"])
def test_result_snapshot(source: str) -> None:
    p = lift.sim.panel(24, 16, start=12, treated=1, staggered=False, seed=2).data
    s = lift.Study(p, question="?", assignment="single_event", lang="en")
    name = "synth.sdid"
    default = s.plan()
    default.table.loc[default.table.method == name, "size"] = 1
    assert s.plan().table.set_index("method").at[name, "size"] == 0
    s.declare(name, unit_weights=False, time_weights=False)
    r = s.run()
    if source == "result":
        r = s.result
    report = s.report()
    assert "Historical false positive rate (10 runs) · 0.2" in report
    r.plan.table.loc[r.plan.table.method == name, "size"] = 0
    assert s.report() == report
    del r.effect.tables["placebo"]
    r.effect.meta["params"]["unit_weights"] = True
    assert len(s.result.effect.tables["placebo"]) == 23
    assert not s.result.effect.meta["params"]["unit_weights"]
    assert s.run().plan.table.set_index("method").at[name, "size"] == 0.2
    assert s.plan().table.set_index("method").at[name, "size"] == 0


def test_result_is_read_only() -> None:
    p = lift.sim.panel(24, 16, start=12, treated=1, staggered=False, seed=2).data
    s = lift.Study(p, question="Change?", assignment="single_event")
    s.declare("synth.sdid", unit_weights=False, time_weights=False)
    r = s.run()
    r.protocol.params["unit_weights"] = True
    r.plan.table.loc[r.plan.table.method == "synth.sdid", "size"] = 0
    with pytest.raises(AttributeError):
        s.result = r
    assert not s.result.protocol.params["unit_weights"]
    assert s.result.plan.table.set_index("method").loc["synth.sdid", "size"] == 0.2
