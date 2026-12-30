import pandas as pd
import pytest

import prodlift as lift
from prodlift import experiment as ex


def test_market_contrast():
    sample = lift.sim.market()
    e = ex.budget_split(sample.data, metric="split")
    naive = ex.mean(sample.data, metric="y")
    print(e.relative, naive.relative, sample.truth["relative"])
    assert e.relative.value == pytest.approx(0.018, abs=0.001)
    assert e.relative.low <= sample.truth["relative"] <= e.relative.high
    assert naive.relative.value == pytest.approx(0.10, abs=0.005)
    assert e.claim == "causal"


def test_period_and_total():
    rows = pd.DataFrame(
        {"u": [0, 0, 1, 2, 3], "d": [0, 0, 0, 1, 1], "a": [1, 2, 5, 7, 11], "b": [2, 1, 1, 0, -4]}
    )
    t = lift.Trial(rows, "d", 0, (lift.Mean("a", "a"), lift.Mean("b", "b")), unit="u")
    assert ex.holdout(t, metric="a").absolute.value == 5
    table = ex.cannibalization(t, own="a", siblings=["b"])
    expected = [5, -4, 1]
    print([e.absolute.value for e in table], expected)
    assert [e.absolute.value for e in table] == expected
    assert table[-1].se == pytest.approx(0)
