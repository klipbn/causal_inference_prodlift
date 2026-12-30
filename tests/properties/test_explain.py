import pandas as pd
import pytest

import prodlift as lift
from prodlift import explain


def test_limits() -> None:
    a = pd.DataFrame({"g": ["old", "both"], "x": [2, 0], "y": [2, 0]})
    b = pd.DataFrame({"g": ["both", "new"], "x": [3, 2], "y": [2, 4]})
    result = explain.lmdi(a, b, ["x", "y"], "g")
    assert result.table.contribution.tolist() == [5, 5]
    with pytest.raises(lift.DataProblem, match="Shapley|Шепли"):
        explain.lmdi(a, b.assign(x=-1), ["x", "y"], "g")
    assert (
        explain.lmdi({"x": 2, "y": 1}, {"x": 1, "y": 2}, ["x", "y"]).table.contribution.iloc[0] < 0
    )


def test_symmetry_and_language() -> None:
    result = explain.shapley({"a": 0, "b": 0}, {"a": 2, "b": 2}, lambda d: d["a"] * d["b"])
    assert result.table.contribution.tolist() == [2, 2]
    assert result.claim == "accounting"
    assert result.summary("en") != result.summary("ru")
    for lang in ("en", "ru"):
        assert not any(
            w in result.summary(lang).lower()
            for w in ("из-за", "причина", "эффект", "cause", "effect")
        )


def test_disjoint_segments() -> None:
    a = pd.DataFrame({"g": list("abcd") * 40, "h": list("xxyy") * 40, "y": 0.0})
    b = a.assign(y=a.g.map({"a": 2, "b": -2, "c": 0, "d": 0}))
    found = explain.segments(a, b, ["g", "h"], "y")
    assert found.table.contribution.to_dict() == pytest.approx({"g=a": 0.5, "g=b": -0.5})
    assert found.total == pytest.approx(0)
