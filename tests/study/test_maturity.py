from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

import prodlift as lift
from prodlift.longterm import Maturity, maturity_from_table
from tests.compare import same


def profile(late: int = 50) -> Maturity:
    rows = [
        (t, k, 100, v)
        for t in range(-5, 6)
        for k, v in enumerate(
            (40 if t % 2 else 60, 60 if t % 2 else 40) if t < 0 else (late, 100 - late)
        )
        if t + k < 6
    ]
    return maturity_from_table(
        pd.DataFrame(rows, columns=list("tkny")),
        cohort="t",
        lag="k",
        exposed="n",
        value="y",
        horizon=2,
    )


def sample() -> lift.Panel:
    i, t = np.indices((24, 6)).reshape(2, -1)
    d = (i < 12) & (t >= 3)
    y = (10 + i % 4 + 4 * d) * (1 - 0.5 * (t == 5))
    return lift.Panel(
        pd.DataFrame({"i": i, "t": t, "y": y, "d": d.astype(int)}), "i", "t", "y", treated="d"
    )


def test_plan_and_report() -> None:
    p = sample()

    def study(p: lift.Panel) -> lift.Study:
        return lift.Study(p, question="Change?", assignment="staged")

    check = next(c for c in study(p).plan().checks if c.id == "study.delay")
    assert all("?" in check.text(lang) for lang in ("ru", "en"))
    q = replace(p, maturity=profile())
    assert q.data.t.max() == 4
    s = study(q)
    s.declare("did.att_gt")
    e = s.run().effect
    assert "Excluded periods: 1" in e.summary("en")
    assert "Excluded periods: 1" in s.report(lang="en")
    assert "Исключено периодов: 1" in e.summary("ru")
    assert e.absolute.value == pytest.approx(4)
    assert not any(c.id == "study.delay" for c in s.plan().checks)
    w = q.window(4, 5)
    assert (w.arrays().cohort[:12] == 3).all()
    assert study(w).plan().start == 3
    assert q.history().data.t.max() == 2


def test_correction_and_window() -> None:
    p = replace(sample(), maturity=profile(), maturity_mode="correct")
    e = lift.did.att_gt(p)
    # Four cohorts closed by t=0. Share .5, Var(share)=.01/3.
    assert e.absolute.value == pytest.approx(4)
    assert e.se == pytest.approx(4 / 0.5 / 3 * np.sqrt(0.01 / 3))
    assert e.tables["group_time"].iloc[-1].se == pytest.approx(8 * np.sqrt(0.01 / 3))
    for q in (p.window(1, 5), replace(p, maturity=profile(90))):
        assert lift.did.att_gt(q).absolute == pytest.approx(e.absolute)
    assert lift.did.att_gt(p.window(0, 4)).se == pytest.approx(0)


def test_corrected_study_and_covariance() -> None:
    p = replace(sample(), maturity=profile(), maturity_mode="correct")
    s = lift.Study(p, question="Change?", assignment="staged")
    s.declare("did.att_gt")
    e = s.run().effect
    assert e.se == pytest.approx(4 / 0.5 / 3 * np.sqrt(0.01 / 3))
    assert "Corrected periods: 1" in s.report(lang="en")
    event = lift.did.att_gt(p, aggregate="event", bands="uniform")
    assert event.tables["event_cov"].iloc[-1, -1] == pytest.approx(64 * 0.01 / 3)
    assert event.se == pytest.approx(e.se)
    with pytest.raises(lift.DataProblem):
        lift.did.twfe(p)


def test_no_future_or_missing_history() -> None:
    p = sample()
    rows = pd.DataFrame({"t": np.arange(6), "y": np.arange(6)})
    m = lift.longterm.maturity(rows, exposed_at="t", converted_at="y", as_of=6, horizon=2)
    with pytest.raises(lift.NotIdentified):
        replace(p, maturity=m, maturity_mode="correct")
    with pytest.raises(lift.DataProblem):
        replace(p, maturity=replace(m, table=m.table.iloc[1:]))
    # A constant calibration profile has zero between-cohort variance.
    rows = pd.DataFrame({"t": np.arange(-6, 6), "y": np.arange(-6, 6)})
    m = lift.longterm.maturity(rows, exposed_at="t", converted_at="y", as_of=6, horizon=2)
    e = lift.did.att_gt(replace(p, maturity=m, maturity_mode="correct"))
    assert e.absolute == pytest.approx(lift.did.att_gt(p).absolute)


@pytest.mark.parametrize(("end", "excluded"), [(4, 0), (5, 1)])
def test_window_exclusions_in_study(end: int, excluded: int) -> None:
    p, m = sample(), profile()
    first = replace(p, maturity=m).window(0, end)
    second = replace(p.window(0, end), maturity=m)
    assert first.fingerprint() == second.fingerprint()
    for panel in (first, second, first.window(0, 5)):
        study = lift.Study(panel, question="Change?", assignment="staged")
        study.declare("did.att_gt")
        study.run()
        assert f"Excluded periods: {excluded}" in study.report(lang="en")
        assert f"Исключено периодов: {excluded}" in study.report(lang="ru")


@pytest.mark.parametrize("correct", [True, False])
def test_neighbours_share_window_calibration(correct: bool) -> None:
    p = sample()
    p = replace(p, data=p.data.assign(z=p.data.y), related=("z",))
    mode = "correct" if correct else "drop"
    p = replace(p, maturity=profile(90), maturity_mode=mode).window(2, 5)
    study = lift.Study(p, question="Change?", assignment="staged")
    study.declare("did.att_gt")
    main, other, total = study.run().neighbours
    for effect, scale in [(main, 1), (other, 1), (total, 2)]:
        assert effect.absolute.value == pytest.approx(4 * scale)
        assert effect.se == pytest.approx(main.se * scale)
        assert f"Excluded periods: {int(not correct)}" in effect.summary("en")
        assert f"Corrected periods: {int(correct)}" in effect.summary("en")


def test_maturity_after_window_preserves_history() -> None:
    p = sample()
    late = replace(p.window(4, 5), maturity=profile())
    assert lift.Study(late, question="Change?", assignment="staged").plan().start == 3
    assert (late.arrays().cohort[:12] == 3).all()
    corrected = replace(p.window(2, 5), maturity=profile(90), maturity_mode="correct")
    assert lift.did.att_gt(corrected).absolute.value == pytest.approx(4)


def test_replace_after_drop_requires_original_data() -> None:
    p = sample()
    frame = p.data.copy()
    frame.loc[(frame.t == 5) & (frame.i < 12), "y"] += 3
    p = replace(p, data=frame)
    dropped = replace(p, maturity=profile())
    for panel in (dropped, dropped.window(1, 5)):
        with pytest.raises(lift.DataProblem, match="original"):
            replace(panel, maturity_mode="correct")
        with pytest.raises(lift.DataProblem, match="original"):
            replace(panel, maturity=None)

    for panel, att, se, counts in [
        (replace(dropped), 4, 0, (1, 0)),
        (replace(dropped.window(0, 4), maturity_mode="correct"), 4, 0, (0, 0)),
        (
            replace(dropped, data=p.data, maturity_mode="correct"),
            6,
            10 / 0.5 / 3 * np.sqrt(0.01 / 3),
            (0, 1),
        ),
    ]:
        study = lift.Study(replace(panel), question="Change?", assignment="staged")
        study.declare("did.att_gt")
        effect = study.run().effect
        assert effect.absolute.value == pytest.approx(att)
        assert effect.se == pytest.approx(se)
        excluded, corrected = counts
        assert f"Excluded periods: {excluded}. Corrected periods: {corrected}" in study.report(
            lang="en"
        )


def test_window_refutations_use_original_calibration() -> None:
    def replay(panel: lift.Panel) -> tuple[float, float]:
        study = lift.Study(panel.window(2, 5), question="Change?", assignment="staged")
        study.declare("did.att_gt")
        effect = study.run().effect
        if panel.maturity is not None:
            assert effect.absolute.value == pytest.approx(4)
            assert effect.se == pytest.approx(8 / 3 * np.sqrt(0.01 / 3))
        names = ["noise_covariate", "leave_one_out"]
        checks = study.refute(names).checks
        assert same(study.refute(names).checks, checks)
        noise, omitted = checks
        assert noise.statistic is not None and omitted.statistic is not None
        assert noise.status == ("pass" if panel.maturity is not None else "fail")
        assert omitted.status == "pass"
        return noise.statistic, omitted.statistic

    p = sample()
    # Historical share 1/2 restores every unit's flat baseline and constant
    # treatment shift. Neither adding noise nor removing a unit changes ATT.
    for late in (50, 90):
        corrected = replace(p, maturity=profile(late), maturity_mode="correct")
        assert replay(corrected) == pytest.approx((0, 4))
    assert replay(p) == pytest.approx((0.046011130016088586, 3.3106060606060606))


@pytest.mark.parametrize("reverse", [False, True])
def test_drop_copy_preserves_exclusions(reverse: bool) -> None:
    p = sample()
    dropped = replace(p, maturity=profile())
    for panel in (dropped, dropped.window(1, 5)):
        frame = panel.data.iloc[::-1].copy() if reverse else panel.data.copy()
        with pytest.raises(lift.DataProblem, match="original"):
            replace(panel, data=frame, maturity_mode="correct")
        with pytest.raises(lift.DataProblem, match="original"):
            replace(panel, data=frame, maturity=None)
        replay = replace(panel, data=frame)
        assert "Excluded periods: 1" in lift.did.att_gt(replay).summary("en")
    corrected = replace(dropped, data=p.data.copy(), maturity_mode="correct").window(2, 5)
    replay = replace(corrected, data=corrected.data.copy(), maturity=profile(90))
    effect = lift.did.att_gt(replace(replay))
    assert effect.absolute.value == pytest.approx(4)
    assert effect.se == pytest.approx(8 / 3 * np.sqrt(0.01 / 3))
    assert "Corrected periods: 1" in effect.summary("en")
