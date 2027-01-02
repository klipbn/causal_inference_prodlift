"""Errors of time series contrasts under first-order autocorrelation."""

import numpy as np
from numpy.typing import NDArray
from scipy.signal import lfilter

Float = NDArray[np.float64]


def _correlate(z: Float, rho: float) -> Float:
    """Multiply by the matrix rho**abs(s - t) in linear time."""
    ahead = lfilter([1.0], [1.0, -rho], z, axis=0)
    back = lfilter([1.0], [1.0, -rho], z[::-1], axis=0)[::-1]
    return np.asarray(ahead + back - z)


def _expected(q: Float, rho: float) -> tuple[float, float]:
    """Return the expected squared residuals and their lagged products.

    Errors have unit variance and q is an orthonormal basis of the design.
    """
    n = len(q)
    rq = _correlate(q, rho)
    lagged = (n - 1) * rho - np.sum(q[1:] * rq[:-1]) - np.sum(rq[1:] * q[:-1])
    lagged += np.sum((q[1:].T @ q[:-1]) * (q.T @ rq))
    return float(n - np.sum(q * rq)), float(lagged)


def persistence(x: Float, residual: Float) -> tuple[float, float]:
    """Estimate the autocorrelation and the variance of regression errors.

    Residuals look less persistent than the errors, especially around a trend
    in a short series. Choose the value whose expected residual autocorrelation
    equals the observed one. Negative estimates become zero, so an interval is
    never narrower than under independent errors. Several series in columns
    share one autocorrelation, and their variances are added.
    """
    power = float(np.sum(residual**2))
    if not power:
        return 0.0, 0.0
    q = np.linalg.qr(x)[0]
    grid = np.linspace(0, 0.95, 39)
    mass, lagged = np.array([_expected(q, rho) for rho in grid]).T
    # With almost no spare residuals the curve is flat or bends back.
    curve = np.maximum.accumulate(lagged / mass)
    seen = float(np.sum(residual[1:] * residual[:-1])) / power
    rho = float(np.interp(seen, curve, grid)) if curve[-1] - curve[0] > 1e-3 else 0.0
    return rho, power / _expected(q, rho)[0]


def contrast_error(x: Float, residual: Float, weights: Float) -> tuple[float, float]:
    """Return the standard error of a weighted sum of errors and its degrees of freedom.

    The first len(residual) weights belong to the fitted periods, the others
    to the following ones. Persistent errors carry fewer independent
    observations, so scale the spare ones as for the variance of a mean.
    """
    rho, variance = persistence(x, residual)
    spare = len(residual) - x.shape[1]
    df = max(spare * (1 - rho) / (1 + rho), min(spare, 3))
    return float(np.sqrt(variance * (weights @ _correlate(weights, rho)))), df
