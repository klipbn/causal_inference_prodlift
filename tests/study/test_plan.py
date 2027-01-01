from dataclasses import replace

import numpy as np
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
    warned = {c.id for c in plan.checks if c.status == "warn"}
    assert "study.related" in warned
    # Two treated units among ten donors have 45 joint placebos, nine or ten treated too few.
    assert ("study.donors" in warned) == (k > 2)


def waves(sizes: list[int], donors: int) -> lift.Study:
    """Launch each group of units one period later than the previous one."""
    start = np.r_[np.repeat(np.arange(len(sizes)) + 7, sizes), np.zeros(donors, int)]
    i, t = np.indices((len(start), 12)).reshape(2, -1)
    y = np.random.default_rng(1).normal(size=len(i))
    frame = pd.DataFrame({"i": i, "t": t, "y": y, "g": start[i]})
    p = lift.Panel(frame, "i", "t", "y", cohort="g")
    return lift.Study(p, question="Change?", assignment="staged")


@pytest.mark.parametrize(
    ("sizes", "donors", "inference", "resolved"),
    [
        ([1], 19, "placebo", False),
        ([1], 20, "placebo", True),
        ([2], 7, "placebo", True),
        ([2], 6, "bootstrap", True),
        ([1, 1], 5, "placebo", True),
        ([1, 1], 4, "placebo", False),
        ([3], 3, "bootstrap", True),
    ],
)
def test_sdid_inference(sizes: list[int], donors: int, inference: str, resolved: bool) -> None:
    """Permute treated units jointly and never resample a launch of one unit."""
    s = waves(sizes, donors)
    assert s.plan().table.set_index("method").loc["synth.sdid", "status"] != "excluded"
    s.declare("synth.sdid")
    effect = s.run().effect
    assert effect.inference == inference and "sdid.lone" not in {c.id for c in effect.checks}
    assert ("sc.coarse" in {c.id for c in effect.checks}) == (not resolved)


def test_placebo_needs_spare_donors() -> None:
    row = waves([1, 1], 2).plan().table.set_index("method").loc["synth.sdid"]
    assert row.status == "excluded" and row.reason_key == "pool"
    geo = lift.sim.panel(50, 12, start=8, treated=26, staggered=False).data
    plan = lift.Study(geo, question="Change?", assignment="random", shared_budget=True).plan()
    assert plan.table.set_index("method").loc["geo.lift", "reason_key"] == "pool"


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
    s = study(1, 12, 3)
    r = s.run()
    assert r.effect is None and r.verdict.code == "no_claim" and r.plan.missing
    r.plan.table["reason"] = "edited"
    assert s.result.plan.table.equals(s.plan().table)


def test_budget() -> None:
    assert _rule("experiment.ab", {"budget"})[0]
    assert _rule("experiment.budget_split", {"budget"})[0] is None
    trial = lift.sim.trial().data
    s = lift.Study(trial, question="Revenue?", assignment="random", shared_budget=True)
    p = s.plan()
    assert p.recommended == "experiment.budget_split"
    assert _rule("experiment.mean", {"budget"})[0] == "budget"
    assert not p.executable  # No per-advertiser allocation records.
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
    # Ten donors give 45 joint placebos for two treated units, enough for p < 0.05.
    effect = s.run().effect
    assert effect.inference == "placebo" and effect.meta["min_p_value"] == pytest.approx(1 / 46)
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


@pytest.mark.parametrize("donors", [1, 2, 3])
@pytest.mark.parametrize("assignment", ["staged", "single_event"])
def test_small_donor_recommendation(donors: int, assignment: str) -> None:
    panel = lift.sim.panel(donors + 1, 8, start=5, treated=1, staggered=False, seed=1).data
    s = lift.Study(panel, question="Change?", assignment=assignment)
    plan = s.plan()
    factor = plan.table.set_index("method").loc["synth.factor"]
    if donors == 1:
        assert factor.status == "excluded" and factor.reason_key == "factor_cv"
    else:
        assert factor.status == "eligible"
    result = s.run()
    assert result.exploratory and result.protocol is None
    if donors == 1 and assignment == "staged":
        assert plan.recommended is None and not plan.executable
        assert factor.reason in plan.missing and result.verdict.code == "no_claim"
        assert result.effect is None
    else:
        assert plan.executable and plan.recommended == result.effect.method


def test_one_donor_explicit_factor_only_exploratory() -> None:
    s = study(1, 2, 5)
    effect = s.explore("synth.factor", factors=0)
    assert any(
        c.id == "study.factor_cv" and c.critical and c.status == "fail" for c in effect.checks
    )
    assert any(c.id == "study.exploratory" for c in effect.checks)
    assert s.result is None and s.journal.specifications == 1
    assert s.run().verdict.code == "no_claim"


@pytest.mark.parametrize("donors", [1, 2, 3])
def test_constant_history(donors: int) -> None:
    p = lift.sim.panel(donors + 1, 8, start=5, treated=1, staggered=False).data
    p.data[p.outcome] = 1.0
    s = lift.Study(p, question="Change?", assignment="staged")
    plan = s.plan()
    assert plan.recommended is None and "constant" in plan.table.reason_key.values
    assert s.run().verdict.code == "no_claim"


def test_unequal_weights_do_not_select_sdid() -> None:
    p = lift.sim.panel(4, 8, start=5, treated=1, staggered=False).data
    p = replace(p, data=p.data.assign(w=pd.factorize(p.data[p.unit])[0] + 1), weight="w")
    s = lift.Study(p, question="Change?", assignment="staged")
    assert s.plan().recommended == "synth.factor"
    assert s.run().effect.method == "synth.factor"


def test_last_cohort_has_only_launch() -> None:
    p = lift.sim.panel(5, 8, start=5, treated=2, staggered=False).data
    frame = p.data.copy()
    unit = frame.loc[frame[p.cohort] == 5, p.unit].iloc[0]
    frame.loc[frame[p.unit] == unit, p.cohort] = 7
    p = replace(p, data=frame, cohort_meaning="includes_launch")
    s = lift.Study(p, question="Change?", assignment="staged")
    assert s.plan().recommended is None and s.run().verdict.code == "no_claim"


def test_no_exposure() -> None:
    p = lift.sim.panel(4, 8, start=5, treated=1, staggered=False).data
    p = replace(p, data=p.data.assign(g=0))
    s = lift.Study(p, question="Change?", assignment="staged")
    assert s.plan().recommended is None and s.run().verdict.code == "no_claim"


def test_screen_propagates_internal_error(monkeypatch: pytest.MonkeyPatch) -> None:
    from prodlift.core import registry

    def broken(*args: object, **kwargs: object) -> None:
        raise lift.DataProblem("unexpected input")

    registry.lookup("design.backtest")
    monkeypatch.setitem(registry._functions, "design.backtest", broken)
    with pytest.raises(lift.DataProblem, match="unexpected input"):
        study(1, 4, 6).plan()


@pytest.mark.parametrize("donors", [1, 2, 3])
@pytest.mark.parametrize("pre", [1, 3, 5])
def test_did_support(donors: int, pre: int) -> None:
    p = lift.sim.panel(donors + 2, pre + 3, start=pre, treated=2, staggered=False, seed=2).data
    s = lift.Study(p, question="Change?", assignment="staged")
    plan = s.plan()
    if donors == 1:
        assert (
            plan.table.loc[plan.table.method.str.startswith("did."), "status"] == "excluded"
        ).all()
        assert not plan.executable and plan.recommended is None
        assert s.run().verdict.code == "no_claim"
    else:
        assert plan.executable and s.run().effect.method == plan.recommended


@pytest.mark.parametrize(("pre", "missing"), [(1, 0), (1, 1), (3, 2), (3, 4)])
def test_did_missing_pair(pre: int, missing: int) -> None:
    p = lift.sim.panel(4, pre + 3, start=pre, treated=2, staggered=False, seed=1).data
    frame = p.data.drop(p.data.index[p.data[p.time] == missing][0])
    s = lift.Study(replace(p, data=frame), question="Change?", assignment="staged")
    plan = s.plan()
    assert plan.recommended is None and not plan.executable
    assert s.run().verdict.code == "no_claim" and plan.missing


def test_automatic_identification_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    from prodlift.core import registry

    s = study(3, 15, 1)
    name = "did.two_by_two"
    assert s.plan().recommended == name
    calls = []

    def fail(panel: lift.Panel) -> None:
        calls.append(panel)
        raise lift.NotIdentified("Insufficient overlap")

    monkeypatch.setitem(registry._functions, name, fail)
    r = s.run()
    assert r.verdict.code == "no_claim" and r.exploratory and r.effect is None
    assert not r.plan.executable and "Insufficient overlap" in r.plan.missing[0]
    r.plan.table["reason"] = "edited"
    assert s.result.plan.table.equals(s.plan().table)
    event = s.journal.events[-1]
    assert event["method"] == name and event["params"]["status"] == "no_claim"
    assert len(calls) == 1 and s.verify(s.journal, s.data).status == "pass"
    s.declare(name)
    with pytest.raises(lift.NotIdentified):
        s.run()


@pytest.mark.parametrize(("pre", "method"), [(1, "did.two_by_two"), (2, "did.att_gt")])
def test_no_overlap(pre: int, method: str) -> None:
    p = lift.sim.panel(4, pre + 3, start=pre, treated=2, staggered=False, seed=3).data
    s = lift.Study(p, question="Change?", assignment="staged")
    plan = s.plan()
    assert plan.table.set_index("method").loc[method, "status"] == "excluded"
    if plan.recommended:
        assert s.run().effect.method == plan.recommended
    else:
        assert s.run().verdict.code == "no_claim"


def test_first_followup_single_exposed() -> None:
    p = lift.sim.panel(4, 5, start=1, treated=2, staggered=False, seed=2).data
    unit = p.data.loc[p.data.g == 1, p.unit].iloc[0]
    p.data.loc[p.data[p.unit] == unit, "g"] = 3
    s = lift.Study(p, question="Change?", assignment="staged")
    plan = s.plan()
    assert plan.table.set_index("method").loc["did.two_by_two", "reason_key"] == "single"
    assert plan.recommended is None and s.run().verdict.code == "no_claim"


@pytest.mark.parametrize("pre", [1, 2, 5])
def test_constant_panel(pre: int) -> None:
    p = lift.sim.panel(4, pre + 3, start=pre, treated=2, staggered=False, seed=2).data
    p.data[p.outcome] = 7.0
    s = lift.Study(p, question="Change?", assignment="staged")
    plan = s.plan()
    assert any(c.id == "study.flat" and c.status == "warn" for c in plan.checks)
    assert plan.recommended is None and s.run().verdict.code == "no_claim"


@pytest.mark.parametrize("pre", [1, 2])
@pytest.mark.parametrize("treated", [True, False])
def test_single_cluster_in_arm(pre: int, treated: bool) -> None:
    p = lift.sim.panel(4, pre + 3, start=pre, treated=2, staggered=False, seed=2).data
    p.data["group"] = p.data[p.unit].mask((p.data.g == pre) == treated, -1)
    s = lift.Study(replace(p, cluster="group"), question="Change?", assignment="staged")
    assert s.plan().recommended is None and s.run().verdict.code == "no_claim"


def test_later_variation_cannot_rescue_flat_pair() -> None:
    p = lift.sim.panel(4, 5, start=1, treated=2, staggered=False, seed=2).data
    p.data.loc[p.data[p.time] <= 1, p.outcome] = 7.0
    s = lift.Study(p, question="Change?", assignment="staged")
    assert s.plan().table.set_index("method").loc["did.two_by_two", "reason_key"] == "flat"
    assert s.run().verdict.code == "no_claim"


@pytest.mark.parametrize("start", [2, 3, 5])
def test_excluded_launch_does_not_supply_variation(start: int) -> None:
    p = lift.sim.panel(4, start + 3, start=start, treated=2, staggered=False, seed=2).data
    frame = p.data.copy()
    frame[p.outcome] = 7.0
    p = replace(p, data=frame, cohort_meaning="includes_launch")
    frame.loc[p.arrays().launch.reshape(-1), p.outcome] = 9.0
    s = lift.Study(replace(p, data=frame), question="Change?", assignment="staged")
    assert any(c.id == "study.flat" for c in s.plan().checks)
    assert s.run().verdict.code == "no_claim"


@pytest.mark.parametrize("treated", [1, 2, 3])
@pytest.mark.parametrize("donors", [1, 2, 3])
@pytest.mark.parametrize("assignment", ["staged", "single_event"])
def test_small_panel_eligible_methods(treated: int, donors: int, assignment: str) -> None:
    panel = lift.sim.panel(
        treated + donors, 8, start=5, treated=treated, staggered=False, seed=1
    ).data
    s = lift.Study(panel, question="Change?", assignment=assignment)
    plan = s.plan()
    result = s.run()
    if plan.recommended is None:
        assert result.verdict.code == "no_claim"
    else:
        assert result.effect.method == plan.recommended
    for name in plan.table.query("status == 'eligible'").method:
        s.declare(name)
        assert s.run().effect.method == name


@pytest.mark.parametrize(("pre", "post"), [(2, 4), (3, 3), (3, 4)])
def test_default_event_windows(pre: int, post: int) -> None:
    s = study(2, 5, pre, post)
    table = s.plan().table.set_index("method")
    for name in ("did.lp", "did.stacked"):
        if pre < 3 or post < 4:
            assert table.loc[name, "status"] == "excluded"
            assert table.loc[name, "reason_key"] == "event_window"
        else:
            assert table.loc[name, "status"] == "eligible"
            s.declare(name)
            assert s.run().effect.method == name


def test_lp_can_use_different_cohorts_for_each_horizon() -> None:
    p = lift.sim.panel(7, 6, start=2, treated=4, staggered=False, seed=1).data
    late = p.data.loc[p.data.g == 2, p.unit].unique()[:2]
    p.data.loc[p.data[p.unit].isin(late), "g"] = 3
    s = lift.Study(p, question="Change?", assignment="staged")
    table = s.plan().table.set_index("method")
    assert table.loc["did.stacked", "reason_key"] == "event_window"
    assert table.loc["did.lp", "status"] == "eligible"
    s.declare("did.lp")
    assert s.run().effect.method == "did.lp"


@pytest.mark.parametrize(("season", "controls"), [(2, ()), (None, ("x",))])
def test_structural_history_budget(season: int | None, controls: tuple[str, ...]) -> None:
    frame = pd.DataFrame({"t": range(3), "y": [1, 2, 4], "x": [1, 2, 3]})
    data = lift.Series(frame, "t", "y", 2, controls=controls, season=season)
    s = lift.Study(data, question="Change?", assignment="single_event")
    assert s.plan().table.set_index("method").loc["series.structural", "status"] == "excluded"
    assert s.run().verdict.code == "no_claim"


def test_constant_series_does_not_identify_a_change() -> None:
    data = lift.Series(pd.DataFrame({"t": range(10), "y": 1.0}), "t", "y", 5)
    study = lift.Study(data, question="Change?", assignment="single_event")
    assert study.plan().recommended is None
    assert study.run().verdict.code == "no_claim"
