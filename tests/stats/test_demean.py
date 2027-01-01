import numpy as np
import pytest

from prodlift.core.errors import DataProblem
from prodlift.stats.demean import absorb


@pytest.mark.parametrize("dimensions", [1, 2, 3])
@pytest.mark.parametrize("weighted", [True, False])
def test_dummy_regression(dimensions: int, weighted: bool) -> None:
    rng = np.random.default_rng(392)
    i, t = np.nonzero(rng.random((36, 9)) < np.linspace(0.05, 0.95, 36)[:, None])
    n = len(i)
    groups = [(2**60 + i), t.astype(str), rng.integers(6, size=n)][:dimensions]
    assert 1 in np.bincount(i)
    w = np.exp(rng.normal(size=n)) if weighted else np.ones(n)
    v = rng.normal(size=(n, 4))
    original = v.copy()
    result = absorb(v, groups, w if weighted else None)
    np.testing.assert_array_equal(v, original)
    d = np.column_stack([g[:, None] == np.unique(g) for g in groups])
    scale = np.sqrt(w[:, None])
    expected = v - d @ np.linalg.lstsq(d * scale, v * scale, rcond=None)[0]
    np.testing.assert_allclose(result, expected, atol=1e-8, rtol=0)
    full = np.column_stack((v[:, 1:], d)) * scale
    beta = np.linalg.lstsq(full, (v * scale)[:, 0], rcond=None)[0][:3]
    adjusted = result * scale
    actual = np.linalg.lstsq(adjusted[:, 1:], adjusted[:, 0], rcond=None)[0]
    np.testing.assert_allclose(actual, beta, atol=1e-8, rtol=0)


def test_chain() -> None:
    # The dummy matrix spans every row, including both singleton endpoints.
    j = np.arange(401)
    v = np.random.default_rng(42).normal(size=len(j))
    np.testing.assert_allclose(absorb(v, (j // 2, (j + 1) // 2)), 0, atol=1e-8)


def test_shapes() -> None:
    np.testing.assert_array_equal(absorb([1, 2], ()), [1, 2])
    np.testing.assert_array_equal(absorb([1, 3, 8], ([0, 0, 1],), [3, 1, 1]), [-0.5, 1.5, 0])
    np.testing.assert_allclose(absorb(np.ones((4, 2)), ([0, 1, 1, 1], [1, 1, 2, 2])), 0)


@pytest.mark.parametrize("weights", [[1, -1], [0, 0], [1, np.nan], [1]])
def test_bad_weights(weights: list[float]) -> None:
    with pytest.raises(DataProblem):
        absorb([1, 2], ([0, 0],), weights)


if __name__ == "__main__":
    from time import perf_counter

    # Keep exactly two million observations after removing 20% of scheduled
    # visits. Half the units enter one period later.
    rng = np.random.default_rng(103)
    scheduled = np.ones((200_000, 13), dtype=bool)
    scheduled[::2, 0] = False
    scheduled.flat[rng.choice(np.flatnonzero(scheduled), 500_000, replace=False)] = False
    unit, period = np.nonzero(scheduled)
    assert len(unit) == 2_000_000 and np.all(np.bincount(unit, minlength=200_000))
    values = rng.standard_normal((len(unit), 2))
    for weights in (None, rng.uniform(0.5, 1.5, len(unit))):
        start = perf_counter()
        residual = absorb(values, (unit, period), weights)
        print(f"weighted={weights is not None} elapsed={perf_counter() - start:.3f}s")
        for labels in (unit, period):
            for column in residual.T:
                sums = np.bincount(labels, column if weights is None else column * weights)
                assert np.max(abs(sums / np.bincount(labels, weights))) <= 1e-10
