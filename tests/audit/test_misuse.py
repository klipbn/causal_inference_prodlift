"""Adversarial examples for causal claims and the limits of input validation."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import prodlift as lift
from docs._ext.registry import generate
from prodlift import experiment as ex

METRICS = (lift.Mean("sales", "y"),)


@pytest.fixture(scope="module")
def pages(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("audit")
    generate(root)
    return root / "methods"


def limits(pages: Path, method: str) -> str:
    page = (pages / f"{method}.md").read_text(encoding="utf-8")
    return page.split("## When to avoid")[1].split("## Sources")[0].lower()


def rollout(start: int = 3) -> lift.Panel:
    i, t = np.indices((60, 8)).reshape(2, -1)
    group = i < 30
    y = 10 + i % 5 + group * (t >= 3) * (3 + i % 3)
    frame = pd.DataFrame({"i": i, "t": t, "y": y, "d": (group & (t >= start)).astype(int)})
    return lift.Panel(frame, "i", "t", "y", treated="d")


def test_late_recorded_launch_erases_lift(pages: Path) -> None:
    assert lift.did.att_gt(rollout()).absolute.value == pytest.approx(4)
    assert lift.did.att_gt(rollout(5)).absolute.value == pytest.approx(0)
    assert "first exposure" in limits(pages, "did.att_gt")


def test_donor_also_receives_launch() -> None:
    t = np.arange(160)
    noise = np.random.default_rng(44).normal(size=(2, len(t)))
    y, x = noise + 100 + 25 * (t >= 130)
    e = lift.series.its(lift.Series(pd.DataFrame({"t": t, "y": y, "x": x}), "t", "y", 130, ("x",)))
    assert e.claim == "forecast"
    assert any(c.status == "warn" and c.params.get("control") == "x" for c in e.checks)


def test_event_rows_inflate_precision(pages: Path) -> None:
    f = pd.DataFrame({"i": range(12), "v": [0, 1] * 6, "y": np.arange(12) // 2 + np.arange(12) % 2})
    events = f.loc[f.index.repeat(40)]
    naive = ex.mean(lift.Trial(events, "v", 0, METRICS), metric="sales")
    valid = ex.mean(lift.Trial(events, "v", 0, METRICS, unit="i"), metric="sales")
    assert naive.p_value < 0.05 < valid.p_value
    assert valid.n["units"] == 12
    assert "event rows" in limits(pages, "experiment.mean")


def test_mediator_in_adjustment() -> None:
    d = np.arange(500) % 2
    m, error = np.random.default_rng(8).normal(size=(2, len(d)))
    m += 0.35 * d
    f = pd.DataFrame({"d": d, "m": m, "y": 2 * m + error})
    cs = lift.CrossSection(f, "y", "d", ("m",), mediator="m")
    e = lift.obs.ipw(cs, "ATE")
    assert any(c.id == "obs.post_treatment" and c.status == "warn" for c in e.checks)


def test_selected_buyers_only(pages: Path) -> None:
    # Both arms generate the same revenue per assigned user.
    f = pd.DataFrame({"v": [0] * 100 + [1] * 100, "y": [0, 0, 2, 2] * 25 + [0, 0, 0, 4] * 25})
    selected = lift.Trial(f[f.y > 0], "v", 0, METRICS, expected_split={0: 0.5, 1: 0.5})
    assert lift.design.srm(selected).status == "fail"
    assert "filter" in limits(pages, "experiment.mean")


def test_retroactive_winner() -> None:
    v = np.arange(400) % 2
    x, noise = np.random.default_rng(37).normal(size=(2, len(v)))
    f = pd.DataFrame({"v": v, "x": x, "y": 20 + 10 * x + noise + 0.6 * v})
    trial = lift.Trial(f, "v", 0, (lift.Mean("m", "y", ("x",)),))
    s = lift.Study(trial, question="Lift?", assignment="random")
    assert s.explore("experiment.mean", metric="m").p_value > 0.05
    assert s.explore("experiment.cuped", metric="m").p_value < 0.05
    assert not s.declare("experiment.cuped", metric="m").before_run
    assert s.run().exploratory and s.journal.specifications >= 2


def test_incomplete_conversions() -> None:
    p = rollout()
    f = p.data.copy()
    f.loc[f.t == 7, "y"] = 0
    table = pd.DataFrame(
        [(t, k, 100, 50) for t in range(-5, 8) for k in range(2) if t + k < 8], columns=list("tkny")
    )
    profile = lift.longterm.maturity_from_table(
        table, cohort="t", lag="k", exposed="n", value="y", horizon=2
    )
    mature = lift.Panel(f, "i", "t", "y", treated="d", maturity=profile)
    assert mature.data.t.max() == 6
    assert lift.did.att_gt(mature).absolute.value == pytest.approx(4)
    assert mature.issues()


def test_shared_budget_invalidates_naive_split() -> None:
    s = lift.Study(
        lift.sim.market().data, question="Revenue?", assignment="random", shared_budget=True
    )
    s.declare("experiment.mean", metric="y")
    assert s.run().effect.claim == "association"


def test_zero_baseline_no_percentage() -> None:
    f = pd.DataFrame({"v": [0, 0, 1, 1], "y": [-1, 1, 8, 10]})
    e = ex.mean(lift.Trial(f, "v", 0, METRICS), metric="sales")
    assert e.relative is None and e.absolute.value == 9
    assert any(c.id == "stats.unbounded" and c.status == "warn" for c in e.checks)


def test_control_lost_in_join() -> None:
    f = pd.DataFrame({"v": 1, "y": range(10)})
    with pytest.raises(lift.DataProblem):
        ex.mean(lift.Trial(f, "v", 0, METRICS), metric="sales")


def test_currency_rescaled_at_launch(pages: Path) -> None:
    t = np.arange(80)
    y = (10 + 0.01 * np.sin(t)) * np.where(t < 60, 1, 100)
    e = lift.series.its(lift.Series(pd.DataFrame({"t": t, "y": y}), "t", "y", 60))
    assert e.absolute.value > 980 and e.claim == "forecast"
    assert "units of measurement" in limits(pages, "series.its")


def test_exposure_used_as_baseline() -> None:
    f = pd.DataFrame({"v": [0, 1] * 40, "y": range(80), "seen": [0, 1, 0, 0] * 20})
    trial = lift.Trial(f, "v", 0, (lift.Mean("m", "y", ("seen",)),), exposed="seen")
    with pytest.raises(lift.DataProblem):
        ex.cuped(trial, metric="m")


def test_arm_switch_within_user() -> None:
    f = pd.DataFrame({"v": [0, 1] * 4, "y": range(8), "i": np.arange(8) // 2})
    with pytest.raises(lift.DataProblem):
        lift.Trial(f, "v", 0, METRICS, unit="i")


def test_rollback_breaks_absorbing_treatment() -> None:
    f = rollout().data.copy()
    f.loc[f.t == 6, "d"] = 0
    with pytest.raises(lift.NotIdentified):
        lift.did.att_gt(lift.Panel(f, "i", "t", "y", treated="d"))


def test_duplicate_panel_join() -> None:
    f = rollout().data
    with pytest.raises(lift.DataProblem):
        lift.Panel(pd.concat([f, f[f.y > 15]]), "i", "t", "y", treated="d")


def test_no_pre_launch_period() -> None:
    with pytest.raises(lift.NotIdentified):
        rollout().window(3, 7).history()


def test_zero_opportunities() -> None:
    f = pd.DataFrame({"v": [0, 1] * 8, "y": 1, "n": [0, 2] * 8})
    with pytest.raises(lift.DataProblem):
        lift.Trial(f, "v", 0, (lift.Ratio("ctr", "y", "n"),))


def test_ambiguous_treatment_pool() -> None:
    f = pd.DataFrame({"v": [0, 1, 2] * 10, "y": [10, 0, 30] * 10})
    with pytest.raises(lift.DataProblem):
        ex.mean(lift.Trial(f, "v", 0, METRICS), metric="sales")


def test_no_first_stage() -> None:
    f = pd.DataFrame({"v": [0, 1] * 20, "y": range(40), "seen": 0})
    with pytest.raises(lift.NotIdentified):
        ex.cace(lift.Trial(f, "v", 0, METRICS, exposed="seen"), metric="sales")


def test_mixed_assignment_within_household() -> None:
    f = pd.DataFrame({"v": [0, 1] * 20, "y": range(40), "home": np.arange(40) // 2})
    with pytest.raises(lift.DataProblem):
        ex.cluster(lift.Trial(f, "v", 0, METRICS, cluster="home"), metric="sales")
