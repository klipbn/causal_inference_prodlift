"""Inference for ratios of jointly asymptotically normal estimates."""

import math
import warnings
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import ndtri, stdtrit

from prodlift.core.errors import DataProblem, stats_message


class Interval(NamedTuple):
    """Engine representation compatible with the public interval fields."""

    value: float
    low: float
    high: float


def _covariance(x: float, y: float, cov: ArrayLike) -> NDArray[np.float64]:
    v = np.asarray(cov, dtype=float)
    if (
        v.shape != (2, 2)
        or not np.isfinite(v).all()
        or not math.isfinite(x)
        or not math.isfinite(y)
        or not np.allclose(v, v.T, rtol=1e-12, atol=0)
        or min(v.diagonal()) < 0
        or abs(v[0, 1]) > math.sqrt(v[0, 0]) * math.sqrt(v[1, 1]) * (1 + 1e-14)
    ):
        raise DataProblem(stats_message("covariance"))
    return v


def ratio(num: float, den: float, cov: ArrayLike) -> tuple[float, float]:
    """Use the delta method for a smooth ratio (arXiv:1803.06336).

    Supply the covariance of the estimates in numerator, denominator order.
    The gradient is (1, -ratio) / den. Assume a denominator away from zero.

    Examples
    --------
    >>> ratio(2, 1, [[1, 0], [0, 0]])
    (2.0, 1.0)
    """
    v = _covariance(num, den, cov)
    if den == 0:
        raise DataProblem(stats_message("denominator"))
    value = float(num) / float(den)
    g = np.array([1.0, -value])
    return value, math.sqrt(max(0.0, g @ v @ g)) / abs(float(den))


def relative(
    effect: float, base: float, cov: ArrayLike, *, level: float, df: float = math.inf
) -> Interval | None:
    """Invert the Fieller test for effect / base (Fieller, 1954).

    Supply the joint covariance of effect and base, including shared controls.
    Assume a normal contrast or pass fixed Welch degrees of freedom for t.
    Warn and return None when the baseline interval includes zero.

    Examples
    --------
    >>> relative(1, 2, [[0, 0], [0, 0]], level=.95)
    Interval(value=0.5, low=0.5, high=0.5)
    """
    v = _covariance(effect, base, cov)
    if not 0 < level < 1 or not df > 0:
        raise DataProblem(stats_message("level"))
    tail = (1 - level) / 2
    q = float(ndtri(tail) if math.isinf(df) else stdtrit(df, tail))
    x, y = float(effect), float(base)
    # The discriminant scales as the fourth power of the measurement unit.
    # Binary rescaling keeps products in range without rounding the inputs.
    scale = max(abs(x), abs(y), math.sqrt(max(v[0, 0], v[1, 1])))
    shift = -math.frexp(scale)[1]
    x, y = math.ldexp(x, shift), math.ldexp(y, shift)
    v = np.ldexp(v, 2 * shift)
    # Solve A*r² - 2*B*r + C <= 0 using the larger root in magnitude.
    a = y * y - q * q * v[1, 1]
    if a <= 0:
        warnings.warn(stats_message("unbounded"), UserWarning, stacklevel=2)
        return None
    b = x * y - q * q * v[0, 1]
    c = x * x - q * q * v[0, 0]
    g = np.array([y, -x])
    disc = q * q * (g @ v @ g - q * q * (v[0, 0] * v[1, 1] - v[0, 1] ** 2))
    root = b + math.copysign(math.sqrt(max(0.0, disc)), b)
    r, s = float(root / a), float(c / root) if root else 0.0
    return Interval(x / y, min(r, s), max(r, s))
