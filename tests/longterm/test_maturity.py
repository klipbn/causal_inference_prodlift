import pandas as pd
import pytest

import prodlift as lift
from prodlift.longterm import maturity, maturity_from_table


def test_dates_and_returns() -> None:
    d = pd.Timestamp("2024-02-28")
    data = pd.DataFrame(
        {
            "c": [d, d, d + pd.Timedelta(days=1)],
            "t": pd.to_datetime(["2024-02-28", "2024-02-29", "2024-03-01"]),
            "y": [10, -2, 99],
        }
    )
    r = maturity(data, exposed_at="c", converted_at="t", as_of="2024-03-01", value="y", horizon=2)
    assert isinstance(r, lift.Maturity)
    assert r.at_risk.tolist() == [3, 2]
    assert r.matured.value == pytest.approx(10 / 3 - 1)
    assert r.share.iloc[-1] == pytest.approx(10 / 7)
    assert r.ready_at.iloc[0] == d + pd.Timedelta(days=1)


@pytest.mark.parametrize("first,ready", [(94, 2), (95, 1), (96, 1)])
def test_exact_threshold(first: int, ready: int) -> None:
    data = pd.DataFrame({"c": 0, "t": [0, 1], "v": [first, 100 - first]})
    r = maturity(data, exposed_at="c", converted_at="t", value="v", as_of=2, horizon=2)
    assert r.ready_at.iloc[0] == ready


def test_support() -> None:
    with pytest.raises(lift.NotIdentified):
        maturity(
            pd.DataFrame({"c": [1], "t": [None]}),
            exposed_at="c",
            converted_at="t",
            as_of=2,
            horizon=2,
        )
    for k, n in [([0, 2], [3, 3]), ([0, 1], [3, 2]), ([0, 0], [2, 2])]:
        with pytest.raises(lift.DataProblem):
            maturity_from_table(
                pd.DataFrame({"c": 0, "k": k, "n": n, "y": 0}),
                cohort="c",
                lag="k",
                exposed="n",
                value="y",
                horizon=3,
            )


@pytest.mark.parametrize("late,drift", [(20, False), (90, True)])
def test_shape(late: int, drift: bool) -> None:
    data = pd.DataFrame(
        [
            (c, k, 1000, y)
            for c in range(6)
            for k, y in enumerate([10, 90] if c < 3 else [late, 200 - late])
        ],
        columns=["c", "k", "n", "y"],
    )
    r = maturity_from_table(data, cohort="c", lag="k", exposed="n", value="y", horizon=2)
    assert any(x.id == "maturity.shift" and x.status == "warn" for x in r.checks) == drift


def test_signed_table_and_calendar() -> None:
    d = pd.Timestamp("2024-02-28")
    next_day = d + pd.Timedelta(days=1)
    rows = pd.DataFrame({"c": [d, d, next_day], "t": [d, next_day, None], "v": [10, -2, 0]})
    a = maturity(rows, exposed_at="c", converted_at="t", as_of="2024-03-01", value="v", horizon=2)
    cells = pd.DataFrame(
        {
            "c": [d, d, next_day],
            "k": [0, 1, 0],
            "n": [2, 2, 1],
            "v": [10, -2, 0],
            "sum_sq": [100, 4, 0],
        }
    )
    b = maturity_from_table(cells, cohort="c", lag="k", exposed="n", value="v", horizon=2)
    pd.testing.assert_frame_equal(a.table, b.table)
    assert a.matured == b.matured
    assert a.summary("ru") != a.summary("en")


def test_no_conversions() -> None:
    data = pd.DataFrame({"c": [0, 1], "t": [None, None]})
    r = maturity(data, exposed_at="c", converted_at="t", as_of=2, horizon=2)
    assert r.share.isna().all() and r.ready_at.isna().all()
    assert r.matured.value == 0


def test_exact_threshold_after_division() -> None:
    rows = pd.DataFrame({"c": 0, "t": [0] * 19 + [1] + [None] * 17})
    cells = pd.DataFrame({"c": 0, "k": [0, 1], "n": 37, "y": [19, 1]})
    a = maturity(rows, exposed_at="c", converted_at="t", as_of=2, horizon=2)
    b = maturity_from_table(cells, cohort="c", lag="k", exposed="n", value="y", horizon=2)
    assert (a.ready_at.iloc[0], b.ready_at.iloc[0]) == (1, 1)
    cells["y"] = [19.0, 1.00000000000001]
    below = maturity_from_table(cells, cohort="c", lag="k", exposed="n", value="y", horizon=2)
    assert below.ready_at.iloc[0] == 2


def test_integer_revenue_needs_second_moment() -> None:
    cells = pd.DataFrame({"c": [0], "k": 0, "n": 4, "y": 2})
    binary = maturity_from_table(cells, cohort="c", lag="k", exposed="n", value="y", horizon=1)
    assert binary.se == 0.25
    assert all("sum_sq" in binary.summary(lang) for lang in ("ru", "en"))
    cells["sum_sq"] = 4
    revenue = maturity_from_table(cells, cohort="c", lag="k", exposed="n", value="y", horizon=1)
    assert revenue.se == pytest.approx(3**0.5 / 4)


@pytest.mark.parametrize(
    "first,last,day", [(0.19, 0.01, 1), (19, 1, 1), (0.19, 0.010000000000000002, 2)]
)
def test_decimal_readiness(first: float, last: float, day: int) -> None:
    cells = pd.DataFrame({"c": [0, 0, 1], "k": [0, 1, 0], "n": 2, "v": [first, last, first]})
    rows = pd.DataFrame({"c": [0, 0, 1, 1], "t": [0, 1, 1, None], "v": [first, last, first, 0]})
    a = maturity_from_table(cells, cohort="c", lag="k", exposed="n", value="v", horizon=2)
    b = maturity(rows, exposed_at="c", converted_at="t", value="v", as_of=2, horizon=2)
    for result in (a, b):
        assert result.at_risk.tolist() == [4, 2]
        assert result.ready_at.tolist() == [day, day + 1]


def test_repeated_decimal_events() -> None:
    rows = pd.DataFrame({"c": 0, "t": [0, 1] * 2000, "v": [0.19, 0.01] * 2000})
    result = maturity(rows, exposed_at="c", converted_at="t", value="v", as_of=2, horizon=2)
    assert result.ready_at.iloc[0] == 1


@pytest.mark.parametrize("scale", [1e-12, 1.0, 1e12])
@pytest.mark.parametrize("amount", [-5000.02, -5000.03])
@pytest.mark.parametrize("count", [3, 50])
def test_grouped_identical_refunds(scale: float, amount: float, count: int) -> None:
    refund = amount * scale
    data = pd.DataFrame({"c": 0, "t": 0, "v": [refund] * count})
    rows = maturity(data, exposed_at="c", converted_at="t", value="v", as_of=1, horizon=1)
    table = (
        data.assign(square=data.v**2)
        .groupby(["c", "t"], as_index=False)
        .agg(n=("v", "size"), v=("v", "sum"), sum_sq=("square", "sum"))
    )
    grouped = maturity_from_table(table, cohort="c", lag="t", exposed="n", value="v", horizon=1)
    assert rows.matured.value == pytest.approx(refund, rel=1e-15, abs=0)
    assert grouped.matured.value == pytest.approx(rows.matured.value, rel=1e-15, abs=0)
    assert grouped.se == rows.se == 0
    pd.testing.assert_series_equal(grouped.ready_at, rows.ready_at)


@pytest.mark.parametrize("scale", [1e-12, 1.0, 1e12])
def test_impossible_refund_variance(scale: float) -> None:
    v = -15000.060000000001 * scale
    table = pd.DataFrame({"c": [0], "k": 0, "n": 3, "v": v, "sum_sq": v**2 / 3 * (1 - 1e-13)})
    with pytest.raises(lift.DataProblem):
        maturity_from_table(table, cohort="c", lag="k", exposed="n", value="v", horizon=1)


def test_small_refund_spread() -> None:
    data = pd.DataFrame({"c": 0, "t": 0, "v": [-5000.02, -5000.020001]})
    result = maturity(data, exposed_at="c", converted_at="t", value="v", as_of=1, horizon=1)
    assert result.se == pytest.approx(abs(data.v.diff().iloc[1]) / 8**0.5, rel=1e-10, abs=0)


@pytest.mark.parametrize("scale", [1e-12, 1.0, 1e12])
def test_impossible_joint_variance(scale: float) -> None:
    # Each lag alone fits two exposures, but both cannot use all of them.
    table = pd.DataFrame({"c": 0, "k": [0, 1], "n": 2, "v": -2 * scale, "sum_sq": 2 * scale**2})
    with pytest.raises(lift.DataProblem):
        maturity_from_table(table, cohort="c", lag="k", exposed="n", value="v", horizon=2)


@pytest.mark.parametrize("scale", [1e-12, 1.0, 1e12])
@pytest.mark.parametrize("delta", [0.0, 0.000001])
def test_many_refund_cohorts(scale: float, delta: float) -> None:
    cohorts = pd.Series(range(118)).repeat(3).reset_index(drop=True)
    values = (-5000.02 + delta * (cohorts % 2)) * scale
    data = pd.DataFrame({"c": cohorts, "t": cohorts, "v": values})
    rows = maturity(data, exposed_at="c", converted_at="t", value="v", as_of=118, horizon=1)
    table = (
        data.assign(square=data.v**2, k=0)
        .groupby(["c", "k"], as_index=False)
        .agg(n=("v", "size"), v=("v", "sum"), sum_sq=("square", "sum"))
    )
    grouped = maturity_from_table(table, cohort="c", lag="k", exposed="n", value="v", horizon=1)
    assert grouped.at_risk.tolist() == rows.at_risk.tolist() == [354]
    assert grouped.matured.value == pytest.approx(rows.matured.value, rel=1e-15, abs=0)
    assert rows.se == pytest.approx(delta * scale / (2 * 354**0.5), rel=1e-5, abs=0)
    assert grouped.se == pytest.approx(rows.se, rel=1e-5, abs=0)
