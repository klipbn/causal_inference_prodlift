"""Exact delta-method reference for two ages sharing calibration cohorts."""

import numpy as np
import pandas as pd
import pytest

import prodlift as lift


def test_shared_lags() -> None:
    # Four independent historical cohorts with cumulative shares
    # (.2, .4) or (.4, .8). Both estimated shares have the same relative
    # error, so averaging two corrected ATTs does not halve their variance.
    rows = [
        (t, k, 100, v)
        for t in range(-6, 5)
        for k, v in enumerate((20, 20, 60) if t % 2 else (40, 40, 20))
        if t + k < 5
    ]
    m = lift.longterm.maturity_from_table(
        pd.DataFrame(rows, columns=list("tkny")),
        cohort="t",
        lag="k",
        exposed="n",
        value="y",
        horizon=3,
    )
    i, t = np.indices((20, 5)).reshape(2, -1)
    y = (10 + 10 * ((i < 10) & (t >= 3))) * np.array([1, 1, 1, 0.6, 0.3])[t]
    p = lift.Panel(
        pd.DataFrame({"i": i, "t": t, "g": 3 * (i < 10), "y": y}),
        "i",
        "t",
        "y",
        cohort="g",
        maturity=m,
        maturity_mode="correct",
    )
    e = lift.did.att_gt(p, aggregate="event")
    expected = 10
    print(e.absolute.value, expected)
    assert e.absolute.value == pytest.approx(expected)
    assert e.se == pytest.approx(10 / np.sqrt(27))
    np.testing.assert_allclose(
        e.tables["event_cov"].to_numpy()[-2:, -2:], 100 / 27, atol=1e-10, rtol=0
    )
