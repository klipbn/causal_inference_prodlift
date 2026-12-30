import pandas as pd
import pytest

from prodlift.longterm import maturity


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
