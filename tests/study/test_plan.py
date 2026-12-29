from dataclasses import replace

import pandas as pd
import pytest

import prodlift as lift
from prodlift.study.plan import _recommend, _rule


def study(k: int, n: int, pre: int, post: int = 2, assignment: str = "staged") -> lift.Study:
    p = lift.sim.panel(n, pre + post, start=pre, treated=k, staggered=False).data
    return lift.Study(p, question="Change?", assignment=assignment)


def test_single() -> None:
    s = study(1, 21, 6, assignment="single_event")
    plan = s.plan()
    assert plan.recommended in ("synth.sc", "synth.sdid")
    t = plan.table.set_index("method")
    assert t.loc["did.att_gt", "status"] == "excluded"
    assert t.loc["synth.sc", "status"] != "excluded"
    assert t.loc["synth.sdid", "status"] != "excluded"
    assert t.loc[t.status == "excluded", "reason"].str.len().min() > 5
    assert s.run().effect.inference == "placebo"


@pytest.mark.parametrize(
    ("k", "expected"), [(2, "synth.sdid"), (9, "synth.sdid"), (10, "did.att_gt")]
)
def test_order(k: int, expected: str) -> None:
    p = lift.sim.panel(k + 10, 7, start=5, treated=k, staggered=False, seed=1).data
    plan = lift.Study(p, question="Change?", assignment="staged").plan()
    assert plan.recommended == expected
    assert {c.id for c in plan.checks if c.status == "warn"} >= {"study.donors", "study.related"}


def test_short() -> None:
    t = study(3, 15, 4).plan().table
    assert (t[t.method.str.startswith("synth.")].status == "excluded").all()
    s = study(3, 15, 1, 1)
    assert s.plan().recommended == "did.two_by_two"
    assert any(c.status == "skip" for c in s.run().effect.checks)


def test_no_controls() -> None:
    s = study(6, 6, 7)
    assert s.plan().recommended.startswith("series.")
    assert s.run().effect.claim == lift.Claim.FORECAST


def test_no_claim() -> None:
    r = study(1, 12, 3).run()
    assert r.effect is None and r.verdict.code == "no_claim" and r.plan.missing


def test_budget() -> None:
    assert _rule("experiment.ab", {"budget"})[0]
    assert _rule("experiment.budget_split", {"budget"})[0] is None
    trial = lift.sim.trial().data
    s = lift.Study(trial, question="Revenue?", assignment="random", shared_budget=True)
    p = s.plan()
    assert p.recommended == "experiment.budget_split"
    assert _rule("experiment.mean", {"budget"})[0] == "budget"
    assert p.executable == (p.recommended in lift.methods().id.values)
    if not p.executable:
        assert p.missing and s.run().verdict.code == "no_claim"


def test_screen() -> None:
    t = pd.DataFrame({"method": ["a", "b"], "status": ["eligible"] * 2, "size": [0.11, 0.10]})
    assert _recommend(t) == "b"
    assert _recommend(t.iloc[:1]) is None


def test_real_history_demotes_att_gt() -> None:
    plan = study(10, 20, 5).plan()
    row = plan.table.set_index("method").loc["did.att_gt"]
    assert row.runs == 10 and row["size"] == 0.2 and row.status == "possible"
    assert plan.recommended != "did.att_gt"


def test_alternative_inference() -> None:
    s = study(1, 14, 5, assignment="single_event")
    assert s.run().effect.inference == "conformal"


def test_first_followup() -> None:
    s = study(4, 16, 1, 4)
    assert s.plan().recommended == "did.two_by_two"
    assert any(c.id == "study.first" for c in s.run().effect.checks)


def test_small_pool_after_demotion() -> None:
    s = study(2, 12, 6)
    p = s.plan()
    assert p.recommended and p.executable
    assert s.run().effect.inference not in {"placebo", "refit_placebo"}
    assert p.table.set_index("method").loc["synth.staggered", "status"] == "excluded"


def test_no_controls_partial_launch() -> None:
    panel = replace(
        lift.sim.panel(6, 11, start=6, treated=6, staggered=False).data,
        cohort_meaning="includes_launch",
    )
    s = lift.Study(panel, question="Change?", assignment="staged")
    assert s.plan().recommended == "series.its"
    assert s.declare("series.its").start == 6
    e = s.run().effect
    frame = panel.data.groupby(panel.time, as_index=False)[panel.outcome].mean()
    direct = lift.series.its(
        lift.Series(frame[frame[panel.time] != 6], panel.time, panel.outcome, 7)
    )
    assert e.claim == lift.Claim.FORECAST
    assert e.absolute.value == pytest.approx(direct.absolute.value)


@pytest.mark.parametrize("treated", [1, 10])
def test_no_complete_followup(treated: int) -> None:
    panel = replace(
        lift.sim.panel(22, 6, start=5, treated=treated, staggered=False).data,
        cohort_meaning="includes_launch",
    )
    result = lift.Study(panel, question="Change?", assignment="staged").run()
    assert result.exploratory and result.verdict.code == "no_claim"
    assert result.effect is None and result.plan.recommended is None
    assert result.plan.start == 5 and result.plan.missing


def test_reversed_treatment() -> None:
    panel = lift.sim.panel(22, 9, start=5, treated=3, switchback=True, staggered=False).data
    s = lift.Study(panel, question="Change?", assignment="staged")
    plan = s.plan()
    assert plan.table.set_index("method").loc["synth.sdid", "status"] == "excluded"
    row = plan.table.set_index("method").loc["did.switchers"]
    assert row.status == "possible" and row["size"] == 0.2
    assert plan.recommended is None and s.run().verdict.code == "no_claim"


def test_reversed_treatment_with_calibrated_history() -> None:
    panel = lift.sim.panel(22, 9, start=5, treated=3, switchback=True, staggered=False, seed=1).data
    s = lift.Study(panel, question="Change?", assignment="staged")
    assert s.plan().recommended == "did.switchers"
    assert s.run().effect.absolute.value == pytest.approx(lift.did.switchers(panel).absolute.value)
