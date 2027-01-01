"""Every method the plan offers must run on the data it was screened for."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

import prodlift as lift

# Nested cross-validation only. Their eligibility rules match synth.sc.
SLOW = {"synth.matrix_completion", "synth.penalized", "synth.trop"}


def rows(n: int = 240) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    x, d = rng.normal(size=n), rng.integers(0, 2, n)
    y = x + 0.5 * d + rng.normal(size=n)
    return pd.DataFrame(
        {
            "x": x,
            "d": d,
            "y": y,
            "b": (y > 0).astype(int),
            "m": d + rng.normal(size=n),
            "w": 1 + rng.random(n),
            "c": np.arange(n) // 4,
            "dose": d + rng.normal(size=n),
            "arm": rng.integers(0, 3, n),
            "label": np.where(d == 1, "new", "old"),
        }
    )


def section(**changes: object) -> lift.CrossSection:
    return lift.CrossSection(
        rows(), **{"outcome": "y", "treatment": "d", "covariates": ("x",), **changes}
    )


SECTIONS = {
    "base": {},
    "no covariates": {"covariates": ()},
    "clusters": {"cluster": "c"},
    "weights": {"weight": "w"},
    "mediator": {"mediator": "m"},
    "binary outcome": {"outcome": "b"},
    "dose": {"treatment": "dose"},
    "three arms": {"treatment": "arm"},
    "labels": {"treatment": "label"},
    "no treatment": {"treatment": None},
}


def check(data: lift.CrossSection | lift.Panel, assignment: str) -> lift.PlanReport:
    def study() -> lift.Study:
        return lift.Study(data, question="Change?", assignment=assignment)

    plan = study().plan()
    offered = plan.table[plan.table.status != "excluded"].method
    for name in set(offered) - SLOW:
        assert np.isfinite(study().explore(name).absolute.value), name
    result = study().run()
    if plan.recommended:
        assert result.effect.method == plan.recommended
    else:
        assert result.effect is None and result.verdict.code == "no_claim" and plan.missing
    return plan


@pytest.mark.parametrize("name", SECTIONS)
def test_observational_rows(name: str) -> None:
    plan = check(section(**SECTIONS[name]), "self_selected")
    expected = {"dose": "obs.dml_plr", "three arms": "obs.dml_plr"}
    if name in ("labels", "no treatment"):
        assert plan.recommended is None
        assert "0 and 1" in plan.table.set_index("method").loc["obs.aipw", "reason"]
    else:
        assert plan.recommended == expected.get(name, "obs.aipw")


@pytest.mark.parametrize("name", SECTIONS)
def test_randomized_rows_point_to_trial(name: str) -> None:
    data = section(**SECTIONS[name])
    assert check(data, "random").recommended is None
    study = lift.Study(data, question="Change?", assignment="random", lang="en")
    assert "Trial" in study.plan().missing[0]
    study.run()
    assert "Trial" in study.report() and "Trial" in study.report(lang="ru")


@pytest.mark.parametrize("name", ["mediation.natural", "uplift.learner"])
def test_other_questions_are_refused_before_fitting(name: str) -> None:
    study = lift.Study(section(mediator="m"), question="Why?", assignment="self_selected")
    assert study.plan().table.set_index("method").loc[name, "reason_key"] == "several"
    with pytest.raises(lift.DataProblem, match="directly"):
        study.explore(name)
    assert study.journal.specifications == 0


@pytest.mark.parametrize(
    ("data", "word"),
    [
        (lift.Trial(rows(), "d", 0, (lift.Mean("m", "y"), lift.Mean("b", "b"))), "metric="),
        (lift.Trial(rows(), "arm", 0, (lift.Mean("m", "y"),)), "variant="),
    ],
    ids=["metrics", "arms"],
)
def test_trial_names_the_open_choice(data: lift.Trial, word: str) -> None:
    study = lift.Study(data, question="Change?", assignment="random")
    assert word in study.plan().missing[0]
    options = {"metric": "m", **({"variant": 2} if word == "variant=" else {})}
    study.declare("experiment.mean", **options)
    assert study.run().effect.method == "experiment.mean"


def test_one_random_date_names_the_alternative() -> None:
    panel = lift.sim.panel(40, 8, start=5, treated=20, staggered=False).data
    plan = lift.Study(panel, question="Change?", assignment="random").plan()
    assert plan.recommended is None and 'assignment="staged"' in plan.missing[0]


def gaps(panel: lift.Panel, treated: bool, periods: tuple[int, ...]) -> lift.Panel:
    exposed = panel.data.groupby(panel.unit).d.transform("max") == treated
    unit = panel.data.loc[exposed, panel.unit].iloc[0]
    drop = (panel.data[panel.unit] == unit) & panel.data[panel.time].isin(periods)
    return replace(panel, data=panel.data[~drop])


@pytest.mark.parametrize("treated", [False, True])
@pytest.mark.parametrize("periods", [(2,), (9,), (0, 1, 2, 3)])
def test_gaps_keep_did(treated: bool, periods: tuple[int, ...]) -> None:
    full = lift.sim.panel(40, 11, start=7, treated=16, seed=3).data
    panel = gaps(full, treated, periods)
    plan = check(panel, "staged")
    table = plan.table.set_index("method")
    assert plan.recommended == "did.att_gt"
    assert table.loc["did.switchers", "reason_key"] == "incomplete"
    assert (table.loc["synth.robust", "reason_key"] == "incomplete") == treated
    effect = lift.Study(panel, question="Change?", assignment="staged").run().effect
    assert any(c.id == "data.holes" and c.statistic == len(periods) for c in effect.checks)
    assert abs(effect.absolute.value - lift.did.att_gt(full).absolute.value) < 0.2


def test_gaps_everywhere_leave_no_complete_pairs() -> None:
    panel = lift.sim.panel(24, 8, start=5, treated=12, staggered=False, seed=3).data
    late = (panel.data.d.groupby(panel.data[panel.unit]).transform("max") == 1) & (
        panel.data[panel.time] == panel.data[panel.unit] % 8
    )
    plan = lift.Study(
        replace(panel, data=panel.data[~late]), question="Change?", assignment="staged"
    ).plan()
    assert plan.table.set_index("method").loc["did.att_gt", "reason_key"] == "pairs"


def test_several_panels_are_passed_directly() -> None:
    p = lift.sim.panel(12, 8, start=6, treated=1, staggered=False, seed=1).data
    study = lift.Study(p, question="?", assignment="single_event", lang="en")
    row = study.plan().table.set_index("method").loc["synth.multi_outcome"]
    assert row["reason_key"] == "multiple"
    with pytest.raises(lift.DataProblem) as error:
        study.explore("synth.multi_outcome")
    assert str(error.value) == row["reason"] and study.journal.specifications == 0
    with pytest.raises(lift.DataProblem, match="panels"):
        lift.synth.multi_outcome(p)
