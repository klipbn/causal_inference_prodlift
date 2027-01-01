from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest

import prodlift as lift


def test_launch(golden: Callable[[str], Any]) -> None:
    df = lift.data.load("mpdta")
    panel = lift.Panel(df, "countyreal", "year", "lemp", cohort="first.treat")
    cells = [
        r
        for r in golden("did_mpdta.r_did_attgt")
        if r["scenario"] == "mpdta_nyt_dr" and r["group"] == r["t"]
    ]
    sizes = df.groupby("first.treat").countyreal.nunique()
    assert len(cells) == 3
    target = np.average([r["att"] for r in cells], weights=[sizes[r["group"]] for r in cells])
    observed = lift.did.switchers(panel).absolute.value
    print(observed, target)
    assert observed == pytest.approx(target, rel=1e-6)


def test_dose_means() -> None:
    # Changes 2,4 at zero, 4,6 at one and 8,10 at three.
    df = pd.DataFrame(
        {
            "i": np.repeat(np.arange(6), 2),
            "t": [0, 1] * 6,
            "y": [0, 2, 0, 4, 0, 4, 0, 6, 0, 8, 0, 10],
            "d": [0] * 4 + [0, 1] * 4,
            "x": [0] * 4 + [0, 1] * 2 + [0, 3] * 2,
        }
    )
    e = lift.did.continuous(lift.Panel(df, "i", "t", "y", treated="d"), dose="x")
    expected = 4
    print(e.absolute.value, expected)
    assert e.absolute.value == expected
    assert e.se == pytest.approx(np.sqrt(5 / 4 + 1 / 2))
    np.testing.assert_allclose(e.tables["dose"].att, [2, 6])
    assert "stronger" in e.summary("en")
    assert "сильн" in e.summary("ru")
