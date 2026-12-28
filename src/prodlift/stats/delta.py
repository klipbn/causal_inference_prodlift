"""Inference for ratios of jointly asymptotically normal estimates."""

import math
import warnings
from fractions import Fraction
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


def _exact_se(num: float, den: float, v: NDArray[np.float64]) -> float:
    """Evaluate the quadratic form before rounding can erase its residual."""
    x, y = Fraction.from_float(float(num)), Fraction.from_float(float(den))
    a, b, c = (Fraction.from_float(float(z)) for z in (v[0, 0], v[0, 1], v[1, 1]))
    variance = (a * y * y - 2 * b * x * y + c * x * x) / y**4
    if variance <= 0:
        return 0.0
    # Convert only the normalized variance to float, since SE can fit even
    # when its square would overflow or underflow.
    n, d = variance.as_integer_ratio()
    exponent = (n.bit_length() - d.bit_length()) // 2
    mantissa = (n << max(0, -2 * exponent)) / (d << max(0, 2 * exponent))
    try:
        return math.ldexp(math.sqrt(mantissa), exponent)
    except OverflowError:
        return math.inf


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
    # Factor the covariance into shared and independent components. Taking
    # their norm avoids squaring a finite SE outside the variance range.
    sx, sy = math.sqrt(v[0, 0]), math.sqrt(v[1, 1])
    rho = float(v[0, 1]) / (sx * sy) if sx and sy else 0.0
    if 1 - abs(rho) <= math.sqrt(math.ulp(1.0)):
        return value, _exact_se(num, den, v)
    # Keep both gradient terms on a common binary scale until after the
    # norm. Even num / den can underflow while its SE is representable.
    n, en = math.frexp(num)
    d, ed = math.frexp(den)
    y, ey = math.frexp(sy)
    weight, ew = math.frexp(n / d * y)
    ew += en + ey - ed
    ex = math.frexp(sx)[1]
    scale = max(ex, ew) if sx and weight else (ex if sx else ew)
    shared = math.ldexp(sx, -scale)
    weighted = math.ldexp(weight, ew - scale)
    residual = math.sqrt((1 - rho) * (1 + rho))
    norm = math.hypot(shared - rho * weighted, residual * weighted)
    try:
        return value, math.ldexp(norm / abs(d), scale - ed)
    except OverflowError:
        return value, math.inf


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
    # Scale each coordinate independently so a large effect cannot erase
    # the baseline variance. Covariances carry both coordinate scales.
    ex = math.frexp(max(abs(x), math.sqrt(v[0, 0])))[1]
    ey = math.frexp(max(abs(y), math.sqrt(v[1, 1])))[1]
    x, y = math.ldexp(x, -ex), math.ldexp(y, -ey)
    v = np.ldexp(v, [[-2 * ex, -ex - ey], [-ex - ey, -2 * ey]])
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
    with np.errstate(over="ignore"):
        low, high = np.ldexp(sorted((r, s)), ex - ey)
    return Interval(float(effect) / float(base), float(low), float(high))
