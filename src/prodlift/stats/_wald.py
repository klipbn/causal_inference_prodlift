"""Wald inference with normal or Student quantiles."""

import math

from scipy.special import stdtr, stdtrit
from scipy.stats import norm


def wald(
    value: float, se: float, level: float, df: float = math.inf
) -> tuple[float, float, float | None]:
    """Return both limits and the two-sided p-value.

    Below one degree of freedom the error is unknown, so nothing is bounded.
    """
    if df < 1:
        return -math.inf, math.inf, None
    if math.isinf(df):
        radius = float(norm.isf((1 - level) / 2) * se)
        p = float(2 * norm.sf(abs(value) / se)) if se else float(value == 0)
    else:
        radius = -float(stdtrit(df, (1 - level) / 2)) * se
        p = float(2 * stdtr(df, -abs(value) / se)) if se else float(value == 0)
    return value - radius, value + radius, p
