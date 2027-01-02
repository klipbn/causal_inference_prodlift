"""Closed-form ATT with one control used twice."""

import pandas as pd
import pytest

import prodlift as lift
from prodlift.obs import match
from tests.compare import same


def test_reuse_variance() -> None:
    cs = lift.CrossSection(
        pd.DataFrame({"x": [0, 10, 1, 2], "d": [0, 0, 1, 1], "y": [1, 5, 4, 6]}), "y", "d", ("x",)
    )
    e = match(cs, estimand="ATT", bias_adjust=False)
    expected = 4
    print(e.absolute.value, expected)
    assert e.absolute.value == expected
    # Two same-arm differences give variances 2 and 8, reuse counts are 2 and 0.
    assert e.se == pytest.approx(((2 + 2 + 2**2 * 8) / 4) ** 0.5)
    assert e.tables["pairs"].control.tolist() == [0, 0]
    assert same(lift.rerun(e, cs), e)
    assert e.claim == "association"
