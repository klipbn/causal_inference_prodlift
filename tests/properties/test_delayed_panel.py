"""Dropping delayed dates must not relabel adoption."""

import numpy as np
import pandas as pd
import pytest

import prodlift as lift


@pytest.mark.parametrize("treated", [True, False])
def test_closed_dates(treated: bool) -> None:
    dates = pd.date_range("2024-01-01", periods=7)
    m = lift.longterm.maturity(
        pd.DataFrame({"t": dates}), exposed_at="t", converted_at="t", as_of="2024-01-08", horizon=3
    )
    i, t = np.indices((20, 7)).reshape(2, -1)
    d = (i < 10) & (t >= 3)
    df = pd.DataFrame({"t": dates[t], "i": i, "g": dates[3], "d": d.astype(int), "y": i + 2 * d})
    df.loc[i >= 10, "g"] = pd.NaT
    p = lift.Panel(
        df,
        "i",
        "t",
        "y",
        treated="d" if treated else None,
        cohort=None if treated else "g",
        maturity=m,
    )
    assert p.data.t.max() == dates[4]
    assert p.history().data.t.max() == dates[2]
    window = p.window(dates[4], dates[6])
    assert lift.Study(window, question="?", assignment="staged").plan().start == dates[3]
    assert lift.did.att_gt(p).absolute.value == pytest.approx(2)
