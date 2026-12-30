from decimal import Decimal

import pandas as pd
import pytest

from prodlift.longterm import maturity, maturity_from_table


def test_timing_only() -> None:
    data = pd.DataFrame(
        [(g, c, c + g if i < 2 else None) for g in (0, 1) for c in range(5) for i in range(10)],
        columns=["g", "c", "t"],
    )
    result = maturity(data, exposed_at="c", converted_at="t", variant="g", as_of=5, horizon=2)
    assert result.matured.value == pytest.approx(0)
    assert result.matured.low < 0 < result.matured.high
    assert result.at_risk.tolist() == [50, 40, 50, 40]
    assert result.table.groupby("variant").raw.mean().nunique() == 2


@pytest.mark.parametrize("power", [-12, 0, 12])
@pytest.mark.parametrize(
    "amounts,first,total,day",
    [
        (("5000", "-4999.81", "0.01"), "0.19", "0.20", 1),
        (("0.1", "0.2", "-0.3"), "0.3", "0", None),
        (("0.1", "0.2", "-0.2999999999999999"), "0.3", "1e-16", 1),
    ],
)
def test_refund_scale(
    power: int, amounts: tuple[str, ...], first: str, total: str, day: int | None
) -> None:
    def scaled(amount: str) -> float:
        return float(Decimal(amount).scaleb(power))

    rows = pd.DataFrame({"c": 0, "t": [0, 0, 1], "v": list(map(scaled, amounts))})
    cells = pd.DataFrame({"c": 0, "k": [0, 1], "n": 3, "v": [scaled(first), scaled(amounts[-1])]})
    a = maturity(rows, exposed_at="c", converted_at="t", value="v", as_of=2, horizon=2)
    b = maturity_from_table(cells, cohort="c", lag="k", exposed="n", value="v", horizon=2)
    for result in (a, b):
        assert result.at_risk.tolist() == [3, 3]
        if day is None:
            assert result.ready_at.isna().all() and result.share.isna().all()
        else:
            assert result.ready_at.tolist() == [day]
            assert result.share.tolist() == [1.0]
        expected = pytest.approx(scaled(total) / 3, rel=1e-15, abs=0)
        assert result.matured.value == expected
        assert result.table.raw.iloc[0] == expected


@pytest.mark.parametrize("power", [-12, 0, 12])
@pytest.mark.parametrize(
    "values,day",
    [
        (["5000", "-4999.81", "0.01"], 1),
        (["0.1", "0.2", "-0.3"], None),
        (["5000", "-4999.81", "0.010000001"], 2),
        (["0.1", "0.2", "-0.29999999999"], 1),
    ],
)
def test_groupby_boundaries(power: int, values: list[str], day: int | None) -> None:
    amounts = [float(Decimal(v).scaleb(power)) for v in values]
    rows = pd.DataFrame({"c": 0, "t": [0, 0, 1], "v": amounts})
    cells = rows.assign(sum_sq=rows.v**2).groupby(["c", "t"], as_index=False).sum()
    cells["n"] = len(rows)
    a = maturity(rows, exposed_at="c", converted_at="t", value="v", as_of=2, horizon=2)
    b = maturity_from_table(cells, cohort="c", lag="t", exposed="n", value="v", horizon=2)
    assert a.se == pytest.approx(b.se, rel=1e-14, abs=0)
    for result in (a, b):
        if day is None:
            assert result.matured.value == 0
            assert result.share.isna().all() and result.ready_at.isna().all()
        else:
            assert result.ready_at.tolist() == [day]
