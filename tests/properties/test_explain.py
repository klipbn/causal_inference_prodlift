import math
from itertools import permutations

import numpy as np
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


@pytest.mark.parametrize("scale", [1, 1000, 10**6, 10**9])
def test_lmdi_scaled_zeros(scale: int) -> None:
    rng = np.random.default_rng(11)
    cols = list("abc")
    a, b = [pd.DataFrame(rng.integers(0, 5, (10, 3)), columns=cols) for _ in range(2)]
    for frame in (a, b):
        frame["a"] *= scale
    expected = int(b.prod(axis=1).sum() - a.prod(axis=1).sum())
    forward = explain.lmdi(a, b, cols)
    reverse = explain.lmdi(b, a, cols)
    assert forward.total == expected == -reverse.total
    assert abs(forward.table.contribution.sum() - expected) <= 1e-9
    assert forward.table.equals(-reverse.table)
    assert forward.summary("ru") != forward.summary("en")
    assert forward.claim == "accounting"


def test_lmdi_close_products() -> None:
    a = {"x": 10**12, "y": 1}
    b = {"x": 10**12 + 1, "y": 1}
    assert explain.lmdi(a, b, list(a)).table.contribution.tolist() == [1, 0]


@pytest.mark.parametrize(("large", "small"), [(10**9, 2**-25), (10**16, 1)])
def test_lmdi_cancellation(large: int, small: float) -> None:
    a = pd.DataFrame({"g": [1, 2], "x": [large, 0], "y": [1, 1]})
    b = a.assign(x=[small, large])
    expected = math.fsum([*b.x, *(-a.x)])
    assert expected == small
    for left, right, change in [(a, b, expected), (b, a, -expected)]:
        result = explain.lmdi(left, right, ["x", "y"], "g")
        assert result.total == change
        assert result.table.contribution.tolist() == [change, 0]
        assert result.table.contribution.sum() == change


def test_lmdi_cancellation_per_factor() -> None:
    a = pd.DataFrame({"x": [10**16, 0, 1], "y": [1, 1, 2]})
    b = a.assign(x=[1, 10**16, 1], y=[1, 1, 5])
    result = explain.lmdi(a, b, ["x", "y"])
    assert result.total == 4
    assert result.table.contribution.tolist() == [1, 3]


def test_lmdi_equal_factors_cancel() -> None:
    a = pd.DataFrame({"x": [10**8, 0], "y": [10**8, 0]})
    b = a.assign(x=[1, 10**8], y=[1, 10**8])
    result = explain.lmdi(a, b, ["x", "y"])
    assert result.total == 1
    assert result.table.contribution.tolist() == [0.5, 0.5]


def test_lmdi_total_below_contribution_spacing() -> None:
    a = pd.DataFrame({"x": [10**16, 1], "y": [1, 0]})
    b = a.assign(x=[1, 1], y=[1, 10**16])
    result = explain.lmdi(a, b, ["x", "y"])
    assert result.total == 1 < math.ulp(1e16)
    assert result.table.contribution.tolist() == [-1e16, 1e16]


@pytest.mark.parametrize("scale", [1, 8, 2**-10])
@pytest.mark.parametrize("n", [10**8, 100000009, 2**31])
def test_lmdi_product_cancellation(scale: float, n: int) -> None:
    a = pd.DataFrame({"x": [n, 0], "y": [n, 1], "fixed": scale})
    b = a.assign(x=[n + 1, 2], y=[n - 1, 1])
    expected = ((n + 1) * (n - 1) + 2 - n * n) * scale
    # The next term in each logarithmic expansion is 1/(6*n), below half an ulp.
    for left, right, sign in [(a, b, 1), (b, a, -1)]:
        result = explain.lmdi(left, right, list(a))
        assert result.total == sign * expected
        assert result.table.contribution.tolist() == [
            sign * scale * (n + 1.5),
            -sign * scale * (n + 0.5),
            0,
        ]
        assert result.table.contribution.sum() == result.total


def test_lmdi_product_cancellation_at_zero() -> None:
    n = 10**8
    a = pd.DataFrame({"x": [1, 0, 1], "y": [n, n + 1, 2], "z": [n, n - 1, 1]})
    b = a.assign(x=[0, 1, 1], y=[n, n + 1, 5])
    result = explain.lmdi(a, b, list(a))
    assert result.total == 2
    assert result.table.contribution.tolist() == [-1, 3, 0]


@pytest.mark.parametrize("order", list(permutations("abcd")))
def test_lmdi_exact_permutations(order: tuple[str, ...]) -> None:
    a, b = np.ones((4, 4)), np.ones((4, 4))
    np.fill_diagonal(a, [0, 0, 1e16, 0])
    np.fill_diagonal(b, [1e16, 1, 0, 3])
    left, right = [pd.DataFrame(data, columns=list("abcd")) for data in (a, b)]
    expected = {"a": 1e16, "b": 1, "c": -1e16, "d": 3}
    forward = explain.lmdi(left, right, list(order))
    reverse = explain.lmdi(right, left, list(order))
    assert forward.total == 4 == -reverse.total
    assert forward.table.contribution.to_dict() == expected
    assert math.fsum(forward.table.contribution) == forward.total
    assert forward.table.contribution.sum() == forward.total
    assert forward.table.equals(-reverse.table)


def test_lmdi_preserves_exact_small_term() -> None:
    a = pd.DataFrame({"x": [1e16, 1, 1], "y": [1, 0, 1], "z": [1, 1, 0]})
    b = a.assign(x=[1, 1, 1], y=[1, 1e16, 1], z=[1, 1, 3])
    result = explain.lmdi(a, b, list(a))
    assert result.total == 4
    assert result.table.contribution.tolist() == [-1e16, 1e16, 3]


def test_equal_shares_stay_equal_below_large_factors_resolution() -> None:
    before, after = np.ones((3, 5)), np.ones((3, 5))
    before[0, 0], before[1, 1], before[2, 2:] = 1e16, 0.0, 0.0
    after[1, 1] = 1e16
    a, b = [pd.DataFrame(data, columns=list("abcde")) for data in (before, after)]
    for order in ("abcde", "edcba", "dabec"):
        result = explain.lmdi(a, b, list(order))
        assert result.total == 2.0
        assert result.table.contribution.loc[list("cde")].tolist() == [1 / 3] * 3
