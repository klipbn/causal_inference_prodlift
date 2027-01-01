import numpy as np
import pandas as pd

import prodlift as lift


def test_firpo():
    # Standardisation gives each stratum half the mass in each arm.
    data = pd.DataFrame(
        {"y": [1, 2, 3, 9, 4, 10, 11, 12], "d": [0] * 4 + [1] * 4, "x": [0, 0, 0, 1, 0, 1, 1, 1]}
    )
    cs = lift.CrossSection(data, "y", "d", ("x",))
    result = lift.qte.effect(cs, q=0.4)
    expected = 4 - 3
    print(result.absolute.value, expected)
    assert result.absolute.value == expected
    assert lift.qte.effect(lift.CrossSection(data, "y", "d"), q=0.4).absolute.value == 10 - 2


def test_transport():
    # F00(2.5)=.5, Q01(.5)=20, treated post median=31.
    df = pd.DataFrame(
        {
            "i": np.repeat(range(8), 2),
            "t": [0, 1] * 8,
            "d": [0] * 8 + [0, 1] * 4,
            "y": [1, 10, 2, 20, 3, 30, 4, 40, 1.5, 28, 2.5, 31, 3.2, 38, 3.8, 44],
        }
    )
    p = lift.Panel(df, "i", "t", "y", treated="d")
    observed = lift.qte.changes_in_changes(p, q=0.5).absolute.value
    expected = 11
    print(observed, expected)
    assert observed == expected


def test_weighted_median_bounds():
    x = np.array([0, 0, 0, 1, 0, 1, 1, 1])
    d = np.repeat([0, 1], 4)
    cs = lift.CrossSection(pd.DataFrame({"x": x, "d": d, "y": x + d}), "y", "d", ("x",))
    # The propensity is 1/4 or 3/4, so both strata have equal IPW mass.
    rows = lift.qte.effect(cs, q=[0.5 - 1e-12, 0.5, 0.5 + 1e-12])
    expected = [(1, 1), (0, 2), (1, 1)]
    print([row.absolute[1:] for row in rows], expected)
    assert [row.absolute[1:] for row in rows] == expected
