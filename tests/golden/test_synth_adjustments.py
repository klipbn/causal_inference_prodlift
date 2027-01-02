import pandas as pd
import pytest

import prodlift as lift
from prodlift import synth
from tests.compare import same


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
    observed = synth.augmented(p, ridge=2).absolute.value
    expected = 1
    print(observed, expected)
    assert observed == pytest.approx(expected)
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
    expected = 1
    print(result.tables["weights"].weight.sum(), expected)
    assert result.tables["weights"].weight.sum() == pytest.approx(expected)
    chosen = synth.penalized(panel, penalty=result.meta["penalty"])
    assert same(result.absolute, chosen.absolute)


def test_refit_rank() -> None:
    # Identical histories imply uniform minimum-norm weights. Leaving one
    # donor out gives errors -4, -8/3, 0, 20/3 for post values 0, 1, 3, 8.
    df = pd.DataFrame(
        {
            "i": [0, 0, 1, 1, 2, 2, 3, 3, 4, 4],
            "t": [1, 2] * 5,
            "g": [2, 2] + [0] * 8,
            "y": [0, 8, 0, 0, 0, 1, 0, 3, 0, 8],
        }
    )
    p = lift.Panel(df, "i", "t", "y", cohort="g")
    e = synth.augmented(p, ridge=1, level=0.6)
    expected = 5
    print(e.absolute.value, expected)
    assert e.absolute.value == pytest.approx(expected)
    assert e.tables["placebos"].att.tolist() == pytest.approx([-4, -8 / 3, 0, 20 / 3])
    assert e.p_value == 2 / 5 and e.meta["min_p_value"] == 1 / 5
    assert e.absolute.low == pytest.approx(5 - 20 / 3)
    assert e.absolute.high == pytest.approx(5 + 20 / 3)
