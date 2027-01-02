from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

import prodlift as lift


def frame():
    return pd.DataFrame(
        {
            "i": [1, 1, 2, 2],
            "t": [1, 2] * 2,
            "y": [2, 6, 4, 7],
            "n": [1, 3, 2, 1],
            "g": [2, 2, 0, None],
            "d": [0, 1, 0, 0],
        }
    )


def panel(df, **kw):
    return lift.Panel(df, "i", "t", "y", cohort="g", **kw)


def test_arrays():
    p = panel(
        frame().assign(x=[None, 3, 4, 5]),
        denominator="n",
        covariates=("x",),
        cohort_meaning="includes_launch",
    )
    a = p.arrays()
    assert isinstance(a, lift.PanelArrays)
    np.testing.assert_equal(a.Y, [[2, 2], [2, 7]])
    np.testing.assert_equal(a.weights, [[1, 3], [2, 1]])
    np.testing.assert_equal(a.D, [[0, 1], [0, 0]])
    np.testing.assert_equal(a.launch, [[False, True], [False, False]])
    np.testing.assert_equal(a.cohort, [2, np.inf])
    assert a.covariates.shape == (2, 2, 1) and np.isnan(a.covariates[0, 0, 0])
    assert p.history().data.t.tolist() == [1, 1]
    assert p.window(2, 2).data.t.tolist() == [2, 2]


def test_validation():
    df = frame()
    with pytest.raises(lift.DataProblem, match="1.*1.*2"):
        panel(pd.concat([df, df.iloc[[1]]]))
    for extra in ({}, {"cohort": "g", "treated": "d"}, {"treated": "y"}):
        with pytest.raises(lift.DataProblem):
            lift.Panel(df, "i", "t", "y", **extra)
    with pytest.raises(lift.NotIdentified):
        panel(df.assign(g=1))
    with pytest.raises(lift.NotIdentified):
        lift.Series(df.iloc[:2], "t", "y", 1)
    assert panel(df.iloc[:3]).issues()[0].status == "warn"


def test_bad():
    df = frame().assign(y=[1, None, 2, 3], n=[1, 1, 0, -1])
    for ctor in (
        lambda **kw: panel(df, denominator="n", **kw),
        lambda **kw: lift.Series(df.assign(t=range(4)), "t", "y", 2, denominator="n", **kw),
        lambda **kw: lift.Trial(df, "d", 0, (lift.Ratio("r", "y", "n"),), **kw),
    ):
        with pytest.raises(lift.DataProblem):
            ctor()
        p = ctor(on_bad_rows="drop")
        c = p.issues()[0]
        assert c.statistic == 3 and c.text("en") != c.text("ru") and len(p.data) == 1
    with pytest.raises(lift.DataProblem):
        lift.CrossSection(df, "y")
    assert len(lift.CrossSection(df, "y", on_bad_rows="drop").data) == 3


def test_switch():
    df = frame().assign(d=[1, 0, 0, 0])
    p = lift.Panel(df, "i", "t", "y", treated="d")
    a = p.arrays()
    assert p.window(1, 1).arrays().cohort is None
    assert a.cohort is None
    np.testing.assert_equal(a.D, [[1, 0], [0, 0]])


@pytest.mark.parametrize("column", ["v", "c", "s"])
def test_trial(column):
    df = frame().assign(v=[0, 0, 1, 1], c=1, s="a", x=np.nan)

    def trial(data):
        return lift.Trial(
            data,
            "v",
            0,
            (lift.Mean("m", "y", ("x",)), lift.Ratio("r", "y", "n"), lift.Quantile("q", "y", 0.9)),
            unit="i",
            cluster="c",
            strata="s",
        )

    assert trial(df).data[["y", "n"]].values.tolist() == [[8, 4], [11, 3]]
    with pytest.raises(lift.DataProblem):
        trial(df.assign(**{column: [0, 1, 1, 1]}))


def test_types():
    df = frame().assign(
        y=[Decimal("1.2")] * 4,
        x=pd.array([1, None, 3, 4], dtype="Int64"),
        z=np.ones(4, np.float32),
        i=[2**60, 2**60, 2**60 + 1, 2**60 + 1],
    )
    p = panel(df, covariates=("x", "z"))
    assert (p.data[["x", "y", "z"]].dtypes == "float64").all()
    assert list(p.arrays().units) == [2**60, 2**60 + 1]


def test_all_started_then_stopped():
    # A switchback may begin switched on, but DiD has no unit left to compare with.
    p = lift.Panel(frame().assign(d=[1, 0, 1, 0]), "i", "t", "y", treated="d")
    for estimate in (lift.did.switchers, lift.did.att_gt, lift.synth.sdid):
        with pytest.raises(lift.NotIdentified):
            estimate(p)


def test_dates():
    t = pd.date_range("2025-01-01", periods=2)
    p = panel(frame().assign(t=list(t) * 2, g=[t[1], t[1], pd.NaT, pd.NaT]))
    np.testing.assert_equal(p.arrays().D, [[0, 1], [0, 0]])
    assert len(p.history().data) == 2


def test_assignment_before_drop():
    with pytest.raises(lift.DataProblem):
        lift.Trial(
            frame().assign(y=[1, None, 2, 3]),
            "d",
            0,
            (lift.Mean("m", "y"),),
            unit="i",
            on_bad_rows="drop",
        )


def test_drop_cannot_hide_duplicate():
    df = pd.concat([frame(), frame().iloc[[0]].assign(y=np.nan)])
    with pytest.raises(lift.DataProblem):
        panel(df, on_bad_rows="drop")


def test_window_preserves_launch():
    df = pd.DataFrame({"i": [1] * 3 + [2] * 3, "t": [1, 2, 3] * 2, "y": 1, "d": [0, 1, 1, 0, 0, 0]})
    p = lift.Panel(df, "i", "t", "y", treated="d", cohort_meaning="includes_launch")
    for source in (p, p.window(2, 3)):
        a = source.window(3, 3).arrays()
        np.testing.assert_equal(a.cohort, [2, np.inf])
        np.testing.assert_equal(a.D, [[1], [0]])
        assert not a.launch.any()
        np.testing.assert_equal(source.window(2, 2).arrays().launch, [[True], [False]])


@pytest.mark.parametrize("period", [False, True])
def test_epoch_launch(period):
    dates = pd.date_range("1969-12-31", periods=3)
    t = dates.to_period("D") if period else dates
    df = pd.DataFrame({"i": [1] * 3 + [2] * 3, "t": t.append(t), "y": 1})
    df["g"] = df.t.where(df.i == 1, pd.NaT)
    df.loc[df.i == 1, "g"] = t[1]
    p = panel(df, cohort_meaning="includes_launch")
    a = p.arrays()
    np.testing.assert_equal(a.cohort, [0, np.inf])
    np.testing.assert_equal(a.D, [[0, 1, 1], [0, 0, 0]])
    np.testing.assert_equal(a.launch, [[False, True, False], [False] * 3])
    assert p.history().data.t.tolist() == [t[0], t[0]]


@pytest.mark.parametrize("last", [1, 0])
def test_history_after_gap(last):
    df = pd.DataFrame(
        {"i": [1] * 3 + [2] * 4, "t": [1, 2, 4, 1, 2, 3, 4], "y": 1, "d": [0, 1, last, 0, 0, 0, 0]}
    )
    p = lift.Panel(df, "i", "t", "y", treated="d")
    for end in (3, 4):
        with pytest.raises(lift.NotIdentified):
            p.window(2, 4).window(3, end).history()


@pytest.mark.parametrize("assignment", [{"cohort": "g"}, {"treated": "d"}])
def test_nanosecond_launch(assignment):
    t = pd.date_range("2025-01-01", periods=3, freq="ns")
    df = pd.DataFrame({"i": [1] * 3 + [2] * 3, "t": t.append(t), "y": 1, "d": [0, 1, 1, 0, 0, 0]})
    df["g"] = [t[1]] * 3 + [pd.NaT] * 3
    p = lift.Panel(df, "i", "t", "y", cohort_meaning="includes_launch", **assignment)
    a = p.arrays()
    np.testing.assert_equal(a.D, [[0, 1, 1], [0, 0, 0]])
    np.testing.assert_equal(a.launch, [[False, True, False], [False] * 3])
    assert int(a.cohort[0]) == t[1].value and a.cohort[1] == np.inf
    assert p.history().data.t.tolist() == [t[0], t[0]]
    assert not p.window(t[2], t[2]).arrays().launch.any()


@pytest.mark.parametrize("last", [1, 0])
def test_drop_preserves_exposure(last):
    df = pd.DataFrame(
        {
            "i": [1] * 3 + [2] * 3,
            "t": [1, 2, 3] * 2,
            "y": [1, None, 3, 4, 5, 6],
            "d": [0, 1, last, 0, 0, 0],
        }
    )
    p = lift.Panel(
        df.iloc[::-1],
        "i",
        "t",
        "y",
        treated="d",
        on_bad_rows="drop",
        cohort_meaning="includes_launch",
    )
    a = p.arrays()
    if last:
        np.testing.assert_equal(a.cohort, [2, np.inf])
    else:
        assert a.cohort is None
    assert not a.launch.any()
    assert p.history().data.t.tolist() == [1, 1]
    with pytest.raises(lift.NotIdentified):
        p.window(2, 3).history()


@pytest.mark.parametrize("assignment", [{"cohort": "g"}, {"treated": "d"}])
@pytest.mark.parametrize("dtype", ["int64", "UInt64"])
def test_large_periods(assignment, dtype):
    b = 2**60
    df = frame()
    df["t"] = pd.array([b, b + 1] * 2, dtype=dtype)
    df["g"] = pd.array([b + 1] * 2 + [0, 0], dtype=dtype)
    p = lift.Panel(df, "i", "t", "y", cohort_meaning="includes_launch", **assignment)
    a = p.arrays()
    np.testing.assert_equal(a.D, [[0, 1], [0, 0]])
    np.testing.assert_equal(a.launch, [[False, True], [False, False]])
    assert int(a.cohort[0]) == b + 1
    assert p.history().data.t.tolist() == [b, b]


def test_drop_removes_only_pre_period():
    df = pd.DataFrame({"i": 1, "t": [1, 2], "y": [None, 3], "d": [0, 1]})
    with pytest.raises(lift.NotIdentified):
        lift.Panel(df, "i", "t", "y", treated="d", on_bad_rows="drop")


def test_numeric_time_strings():
    df = pd.DataFrame({"i": [1] * 3, "t": ["1", "2", "10"], "y": [1, 2, 3], "d": [0, 0, 1]})
    p = lift.Panel(df, "i", "t", "y", treated="d")
    np.testing.assert_equal(p.arrays().cohort, [10])
    np.testing.assert_equal(p.window("2", 10).arrays().periods, [2, 10])
    assert p.history().data.t.tolist() == [1, 2]
    s = lift.Series(df, "t", "y", "10")
    assert s.start == 10 and s.data.t.tolist() == [1, 2, 10]
    with pytest.raises(lift.DataProblem):
        p.window("bad", 10)
    with pytest.raises(lift.DataProblem):
        lift.Series(df, "t", "y", "2020-01-01")


@pytest.mark.parametrize(
    "t", [["1", "01"], ["1", "bad"], ["1", "2025-01-01"], [1, "2"], ["a", "b"]]
)
def test_invalid_times(t):
    df = pd.DataFrame({"i": [1, 1], "t": t, "y": [1, 2], "d": [0, 1]})
    with pytest.raises(lift.DataProblem):
        lift.Panel(df, "i", "t", "y", treated="d")
    with pytest.raises(lift.DataProblem):
        lift.Series(df, "t", "y", 3)


def test_date_scale():
    dates = ["2025-01-01", "2025-01-02"]
    df = frame().assign(t=dates * 2, g=[dates[1]] * 2 + ["0", ""])
    p = panel(df)
    a = p.arrays()
    assert a.periods[1] == a.cohort[0] == pd.Timestamp(dates[1]).value
    np.testing.assert_equal(a.D, [[0, 1], [0, 0]])
    assert len(p.window(*dates).data) == 4
    assert lift.Series(df.iloc[:2], "t", "y", dates[1]).start == pd.Timestamp(dates[1])
    with pytest.raises(lift.DataProblem):
        lift.Series(df.iloc[:2].assign(t=[dates[0], dates[1] + "T00:00:00"]), "t", "y", dates[1])
    with pytest.raises(lift.DataProblem):
        panel(df.assign(g=2))
    with pytest.raises(lift.DataProblem):
        panel(df.assign(t=[1, 2] * 2, g=pd.Timestamp(dates[1])))
