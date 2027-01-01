import pandas as pd
import pytest

from prodlift import Panel, switchback


def test_known_exposure():
    # CC, DD, CC, DD. Stable cells at 1,3,5,7 have probability 1/2.
    df = pd.DataFrame({"i": 0, "t": range(8), "d": [0, 0, 1, 1] * 2, "y": [0, 1, 0, 3, 0, 2, 0, 5]})
    p = Panel(df, "i", "t", "y", treated="d")
    e = switchback.effect(p, 1, "ht", starts=(0, 2, 4, 6), covariates=False)
    expected = 2 * (3 - 1 + 5 - 2) / 7
    print(e.absolute.value, expected)
    assert e.absolute.value == pytest.approx(expected)


@pytest.mark.parametrize(("assignment", "inverse"), [("random", 4), ("balanced", 6)])
def test_joint_probability(assignment, inverse):
    # Two distinct blocks in each stable history. P(DD)=2/4 * 1/3 under balance.
    df = pd.DataFrame({"i": 0, "t": range(4), "d": [0, 0, 1, 1], "y": [8, 1, 9, 4]})
    p = Panel(df, "i", "t", "y", treated="d")
    result = switchback.effect(p, 1, "ht", assignment=assignment, covariates=False)
    expected = (4 - 1) * inverse / 3
    print(result.absolute.value, expected)
    assert result.absolute.value == pytest.approx(expected)
