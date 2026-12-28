import pandas as pd
import pytest

import prodlift as lift
from prodlift import synth


def test_two_donors() -> None:
    df = pd.DataFrame(
        {
            "i": [0, 0, 1, 1, 2, 2],
            "t": [1, 2] * 3,
            "y": [3.0, 6, 0, 0, 2, 4],
            "g": [2, 2, 0, 0, 0, 0],
        }
    )
    p = lift.Panel(df, "i", "t", "y", cohort="g")
    # Centered donor variance sum is two. Ridge two halves the extrapolation.
    assert synth.augmented(p, ridge=2).absolute.value == pytest.approx(1)
    assert synth.multi_outcome([p, p])[0].absolute.value == pytest.approx(2)
    df.loc[0, "y"] = 0.5
    q = lift.Panel(df, "i", "t", "y", cohort="g")
    # (2w-.5)^2 + .5(.25+2w) has minimum at w=1/8.
    assert synth.penalized(q, penalty=0.5).absolute.value == pytest.approx(5.5)
    # Stacking targets 3 and .5 gives an optimal prediction of 1.75.
    for effect in synth.multi_outcome([p, q]):
        assert effect.absolute.value == pytest.approx(2.5)


def test_prop99_cv() -> None:
    df = lift.data.load("prop99")
    df["g"] = 1989 * (df.State == "California")
    panel = lift.Panel(df, "State", "Year", "PacksPerCapita", cohort="g")
    result = synth.penalized(panel)
    assert result.tables["weights"].weight.sum() == pytest.approx(1)
    assert (
        result.absolute.value
        == synth.penalized(panel, penalty=result.meta["penalty"]).absolute.value
    )
