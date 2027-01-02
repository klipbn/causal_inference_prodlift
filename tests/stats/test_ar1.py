"""Errors of time series contrasts under first-order autocorrelation."""

import numpy as np
import pytest
from scipy.linalg import toeplitz

from prodlift.stats._ar1 import contrast_error, persistence


def design(n: int, start: int) -> np.ndarray:
    t = np.arange(n)
    return np.column_stack((np.ones(n), t, t >= start, np.maximum(t - start, 0))).astype(float)


def noise(rng: np.random.Generator, rho: float, n: int, runs: int) -> np.ndarray:
    return rng.normal(size=(runs, n)) @ np.linalg.cholesky(toeplitz(rho ** np.arange(n))).T


def test_matches_dense_matrices() -> None:
    """Invert the expected residual autocorrelation computed with full matrices."""
    x = design(30, 20)
    maker = np.eye(30) - x @ np.linalg.pinv(x)
    residual = maker @ noise(np.random.default_rng(3), 0.6, 30, 1)[0]
    rho, variance = persistence(x, residual)
    assert 0 < rho < 0.95
    spread = maker @ toeplitz(rho ** np.arange(30)) @ maker
    seen = residual[1:] @ residual[:-1] / (residual @ residual)
    assert np.trace(spread, offset=1) / np.trace(spread) == pytest.approx(seen, abs=2e-3)
    assert variance == pytest.approx(residual @ residual / np.trace(spread))
    # Periods after the fitted history share its correlation.
    w = np.r_[np.linspace(-1, 1, 30), 2, 0, 1]
    error, df = contrast_error(x, residual, w)
    assert df == pytest.approx(26 * (1 - rho) / (1 + rho))
    assert error**2 == pytest.approx(variance * w @ toeplitz(rho ** np.arange(33)) @ w)


def test_removes_bias() -> None:
    rng = np.random.default_rng(5)
    x = design(60, 40)
    maker = np.eye(60) - x @ np.linalg.pinv(x)
    e = noise(rng, 0.5, 60, 1000) @ maker
    raw = np.mean((e[:, 1:] * e[:, :-1]).sum(1) / (e**2).sum(1))
    corrected = np.mean([persistence(x, r)[0] for r in e])
    assert raw < 0.42 and corrected == pytest.approx(0.5, abs=0.03)


def test_independent_errors_keep_the_classical_formula() -> None:
    x = design(12, 8)
    y = np.array([1.0, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1])
    residual = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
    w = x @ np.linalg.inv(x.T @ x) @ np.array([0, 0, 1, 1.5])
    error, df = contrast_error(x, residual, w)
    # Alternating residuals would only narrow the interval.
    assert persistence(x, residual)[0] == 0 and df == 8
    assert error == pytest.approx(np.sqrt(residual @ residual / 8 * w @ w))
    assert contrast_error(x, np.zeros(12), w) == (0.0, 8)
