import numpy as np
import pandas as pd
import pytest

import prodlift as lift


def panel(y):
    n = len(y) // 2
    return lift.Panel(
        pd.DataFrame(
            {"i": np.repeat(range(n), 2), "t": [0, 1] * n, "d": [0] * n + [0, 1] * (n // 2), "y": y}
        ),
        "i",
        "t",
        "y",
        treated="d",
    )


def test_shift():
    cs = lift.CrossSection(
        pd.DataFrame({"y": np.r_[0:100, 7:107], "d": np.repeat([0, 1], 100)}), "y", "d"
    )
    rows = lift.qte.effect(cs, q=[0.1, 0.5, 0.9])
    for e in rows:
        assert e.absolute.value == 7
        assert e.tables["quantiles"].eval("band_low <= low and high <= band_high").all()
        assert lift.rerun(e, cs).to_json() == e.to_json()
    for q in [0, 1, [], [0.1, np.nan]]:
        with pytest.raises(lift.DataProblem):
            lift.qte.effect(cs, q=q)


def test_monotone():
    x = np.arange(1.0, 101.0)
    y = np.vstack([np.column_stack((x, 2 * x)), np.column_stack((x, 2 * x + 3))]).ravel()
    p, s = panel(y), panel(y**3)
    for a, b in zip(
        lift.qte.changes_in_changes(p, q=[0.5, 0.9]),
        lift.qte.changes_in_changes(s, q=[0.5, 0.9]),
        strict=True,
    ):
        assert a.absolute.value == 3
        assert b.absolute.value == a.observed**3 - a.counterfactual**3
    m = lift.did.two_by_two(p)
    assert not np.isclose(
        lift.did.two_by_two(s).absolute.value, m.observed**3 - m.counterfactual**3
    )


def test_bounds():
    p = panel([0, 0, 0, 1, 1, 2, 1, 3, 0, 2, 0, 2, 1, 3, 1, 3])
    e = lift.qte.changes_in_changes(p, q=0.5)
    assert np.isnan(e.absolute.value)
    assert e.absolute[1:] == (1, 2)
    assert "nan" not in e.summary("ru").lower()
    cs = lift.CrossSection(
        pd.DataFrame({"y": [0, 0, 1, 1, 1, 1, 2, 2], "d": [0] * 4 + [1] * 4}), "y", "d"
    )
    assert lift.qte.effect(cs, q=0.5).absolute[1:] == (0, 2)
