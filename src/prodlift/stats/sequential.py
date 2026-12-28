"""Time-uniform inference for a running mean."""

from math import isfinite, log, log1p, sqrt

from prodlift.core.errors import invalid_data


def confidence_sequence(
    mean: float, sd: float, n: int, *, alpha: float, planned_n: int
) -> tuple[float, float]:
    """Return the two-sided asymptotic Gaussian mixture sequence (arXiv:2103.06476).

    Assumes independent identically distributed observations with finite
    positive variance. Pass the running standard deviation, not the standard
    error. Fix planned_n before monitoring. With estimated variance the
    guarantee is asymptotic and early looks may be unreliable.

    Examples
    --------
    >>> lo, hi = confidence_sequence(0, 1, 1000, alpha=.05, planned_n=1000)
    >>> round(hi, 5)
    0.09598
    """
    if not isfinite(mean) or not isfinite(sd) or sd < 0:
        raise invalid_data("mean, sd")
    if not 0 < alpha < 1 or not (0 < n and 0 < planned_n and isfinite(n) and isfinite(planned_n)):
        raise invalid_data("alpha, n, planned_n")
    penalty = -2 * log(alpha)
    rho2 = (penalty + log1p(penalty)) / planned_n
    t = n * rho2
    width = sd * sqrt((1 + 1 / t) * (penalty + log1p(t)) / n)
    return float(mean - width), float(mean + width)
