import os

import numpy as np
import pytest

from prodlift.stats.simplex import solve


def test_kkt() -> None:
    rng = np.random.default_rng(24)
    worst = 0.0
    for i in range(max(200, int(os.getenv("PRODLIFT_RUNS", "200")))):
        n, k = rng.integers(2, 45, size=2)
        a, b = rng.normal(size=(n, k)), rng.normal(size=n)
        if i % 5 == 0:
            a[:, -1] = a[:, 0]
        if i % 7 == 0:
            b = a.mean(axis=1)
        ridge = 0.25 if i % 2 else 0.0
        intercept = bool(i % 4 < 2)
        v = rng.uniform(0, 3, n) if i % 8 < 4 else None
        fit = solve(a, b, ridge=ridge, intercept=intercept, weights=v)
        w = fit.weights
        assert w.min() >= 0 and abs(w.sum() - 1) < 1e-12
        r = a @ w + fit.intercept - b
        weighted = r if v is None else v * r
        if intercept:
            assert abs(weighted.sum()) < 1e-7
        else:
            assert fit.intercept == 0
        g = 2 * (a.T @ weighted + ridge * w)
        worst = max(worst, float(np.max(g[w > 0]) - g.min()))
        assert worst < 1e-7, i
    print("max KKT error", worst)


def _mixes(rng: np.random.Generator, i: int) -> tuple[np.ndarray, np.ndarray]:
    """Targets inside the donor hull, on one of its faces or among repeated donors."""
    n, k = int(rng.integers(1, 12)), int(rng.integers(3, 60))
    a = rng.normal(size=(n, k)) * 10.0 ** rng.integers(-3, 4)
    use = np.arange(k) if i % 3 else rng.permutation(k)[: max(2, k // 4)]
    if i % 5 == 0:
        a[:, k // 2 :] = a[:, : k - k // 2]
    return a, a[:, use] @ rng.dirichlet(np.ones(len(use)))


def test_ties_resolve_to_the_most_even_weights() -> None:
    rng = np.random.default_rng(71)
    checked = 0
    for i in range(300):
        a, b = _mixes(rng, i)
        w = solve(a, b).weights
        scale = np.abs(a - b[:, None]).max()
        x = np.vstack(((a - b[:, None]) / scale, np.ones(len(w))))
        np.testing.assert_allclose(x @ w, np.r_[np.zeros(len(b)), 1], atol=1e-9)
        # KKT for the least norm: w = max(0, x'u) for some multipliers u.
        on = w > 1e-9
        u = np.linalg.lstsq(x[:, on].T, w[on], rcond=None)[0]
        np.testing.assert_allclose(x[:, on].T @ u, w[on], atol=1e-7, err_msg=str(i))
        # Multipliers are unique only when the used donors span every constraint.
        if np.linalg.matrix_rank(x[:, on]) == np.linalg.matrix_rank(x):
            checked += 1
            assert (x[:, ~on].T @ u).max(initial=0) < 1e-7, i
    assert checked > 200


def test_ties_never_need_a_singular_system(monkeypatch: pytest.MonkeyPatch) -> None:
    """OpenBLAS on Linux refuses a matrix that Accelerate on macOS still solves."""
    invert = np.linalg.solve

    def strict(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        assert np.linalg.eigvalsh(a)[0] > 1e-13
        return invert(a, b)

    monkeypatch.setattr(np.linalg, "solve", strict)
    rng = np.random.default_rng(71)
    for i in range(300):
        solve(*_mixes(rng, i))


def test_donor_order_does_not_change_weights() -> None:
    rng = np.random.default_rng(72)
    for i in range(150):
        a, b = _mixes(rng, i)
        if i % 2:
            b = b + rng.normal(size=len(b)) * np.abs(a).max()
        order = rng.permutation(a.shape[1])
        direct, shuffled = solve(a, b).weights, solve(a[:, order], b).weights
        np.testing.assert_allclose(shuffled, direct[order], atol=1e-7, err_msg=str(i))
        np.testing.assert_allclose(solve(a * 3.7, b * 3.7).weights, direct, atol=1e-7)
