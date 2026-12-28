import numpy as np
import pytest

from prodlift.core.errors import DataProblem
from prodlift.stats.simplex import solve


def test_weighted_ridge() -> None:
    # Profiling out the constant leaves .75*(x-1)^2 + .375*(x^2+(1-x)^2).
    fit = solve(
        [[0, 0], [1, 0], [0, 50]], [2, 3, -100], weights=[1, 3, 0], intercept=True, ridge=0.375
    )
    np.testing.assert_allclose(fit.weights, [0.75, 0.25])
    assert fit.intercept == pytest.approx(2.1875)
    assert fit.loss == pytest.approx(0.28125)


def test_one_donor() -> None:
    fit = solve([[1], [2]], [2, 4])
    assert fit.weights.tolist() == [1]
    assert fit.loss == pytest.approx(5)


@pytest.mark.parametrize("v", [[0, 0], [-1, 2], [1], [np.nan, 1]])
def test_invalid_weights(v: list[float]) -> None:
    with pytest.raises(DataProblem, match="weights"):
        solve(np.eye(2), [1, 2], weights=v)


def test_invalid_ridge() -> None:
    with pytest.raises(DataProblem, match="ridge"):
        solve(np.eye(2), [1, 2], ridge=-1)
