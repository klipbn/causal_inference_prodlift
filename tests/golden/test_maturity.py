import pandas as pd
import pytest

from prodlift.longterm import maturity, maturity_from_table
from tests.compare import same


def test_hand_calculated() -> None:
    data = pd.DataFrame({"c": [0, 0, 1, 1, 2, 2], "t": [2, None, 1, 2, 2, None]})
    rows = maturity(data, exposed_at="c", converted_at="t", as_of=3, horizon=3)
    cells = pd.DataFrame(
        {"c": [0, 0, 0, 1, 1, 2], "k": [0, 1, 2, 0, 1, 0], "n": 2, "y": [0, 0, 1, 1, 1, 1]}
    )
    agg = maturity_from_table(cells, cohort="c", lag="k", exposed="n", value="y", horizon=3)
    expected = [6, 4, 2]
    print(rows.at_risk.tolist(), expected)
    assert rows.at_risk.tolist() == expected
    assert same(rows.matured, agg.matured)
    pd.testing.assert_frame_equal(rows.table, agg.table)
    assert rows.matured.value == pytest.approx(2 / 6 + 1 / 4 + 1 / 2)
    a, b, c = 2 / 36, 1 / 16, 1 / 4
    assert rows.se**2 == pytest.approx(
        (0.5 - a - b - c) ** 2
        + (a + b + c) ** 2
        + (1 / 6 - a - b) ** 2
        + (0.25 - a - b) ** 2
        + (1 / 6 - a) ** 2
        + a * a
    )
