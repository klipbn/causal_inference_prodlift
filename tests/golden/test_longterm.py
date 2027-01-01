import pandas as pd
import pytest

from prodlift import Mean, Trial
from prodlift.longterm import ppi, surrogate_index


def test_linear_identity() -> None:
    # Historical Y = 2S + 1. Trial adds 3 directly to treated outcomes.
    df = pd.DataFrame(
        {
            "a": [0] * 6 + [1] * 6,
            "s": [0, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 12],
            "m": [1] * 4 + [0] * 2 + [1] * 4 + [0] * 2,
        }
    )
    history = df.assign(y=2 * df.s + 1)
    df["y"] = (history.y + 3 * df.a).where(df.m == 1)
    trial = Trial(df, "a", 0, (Mean("s", "s"),))
    r = ppi(trial, metric="y", surrogates=["s"], labeled="m")
    expected = 7
    print(r.absolute.value, expected)
    assert r.absolute.value == pytest.approx(expected)
    assert r.se == pytest.approx((4 * (3.5 + 15.5) / 6) ** 0.5)
    index = surrogate_index(trial, history=history, surrogates=["s"], outcome="y")
    assert index.absolute.value == pytest.approx(4)
    assert index.se == pytest.approx(r.se)


def test_binary_tail_couplings() -> None:
    # Equal assignment and Bernoulli(1/2) in both strata permit Y=A or Y=1-A.
    df = pd.DataFrame({"a": [0, 0, 1, 1], "s": [0, 1, 0, 1]})
    trial = Trial(df, "a", 0, (Mean("s", "s"),))
    result = surrogate_index(trial, history=df.assign(y=df.a), surrogates=["s"], outcome="y")
    expected = [-1, -0.5, 0, 0.5, 1]
    print(result.tables["sensitivity"].ate.tolist(), expected)
    assert result.tables["sensitivity"].ate.tolist() == pytest.approx(expected)
    assert any(c.id == "longterm.rare" and c.status == "warn" for c in result.checks)
    for lang in ("ru", "en"):
        assert all(c.text(lang) for c in result.checks)
