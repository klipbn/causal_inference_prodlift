"""Time-uniform inference for a running mean."""

from math import inf, isclose, isfinite, lgamma, log, log1p, pi, sqrt

from prodlift.core.errors import invalid_data


def _binary_sequence(
    mean: float, sd: float, n: int, alpha: float, bounds: tuple[float, float]
) -> tuple[float, float]:
    """Invert the Jeffreys mixture likelihood ratio using Ville's inequality."""
    low, high = bounds
    span = high - low
    if not (low <= mean <= high and 0 < span < inf and int(n) == n):
        raise invalid_data("binary_bounds, mean, n")
    count = n * ((mean - low) / span)
    k = round(count)
    if abs(count - k) > 1e-6:
        raise invalid_data("binary_bounds, mean, n")
    p = k / n
    sigma = sqrt(p * (1 - p)) * span
    if not (isclose(sd, sigma) or (n > 1 and isclose(sd, sigma * sqrt(n / (n - 1))))):
        raise invalid_data("binary_bounds, sd")
    log_mix = lgamma(k + 0.5) + lgamma(n - k + 0.5) - lgamma(n + 1) - log(pi)
    threshold = log_mix + log(alpha)

    def endpoint(outside: float) -> float:
        # Keep the outer bracket so rounding the root cannot narrow the set.
        inside = p
        for _ in range(55):
            q = (outside + inside) / 2
            if q == outside or q == inside:
                break
            if k * log(q) + (n - k) * log1p(-q) < threshold:
                outside = q
            else:
                inside = q
        return low + span * outside

    return endpoint(0.0) if k else low, endpoint(1.0) if k < n else high


def confidence_sequence(
    mean: float,
    sd: float,
    n: int,
    *,
    alpha: float,
    planned_n: int,
    binary_bounds: tuple[float, float] | None = None,
) -> tuple[float, float]:
    """Return the two-sided asymptotic Gaussian mixture sequence (arXiv:2103.06476).

    Assumes independent identically distributed observations with finite
    positive variance. Pass the running standard deviation, not the standard
    error. Fix planned_n before monitoring. With estimated variance the
    guarantee is asymptotic and early looks may be unreliable.

    Zero empirical variance gives the whole real line in this mode.

    Set binary_bounds=(low, high) only for iid observations taking exactly
    those two known values. The mean must recover the integer count of high
    values and sd must use ddof 0 or 1. Inverting the Jeffreys beta mixture
    gives simultaneous coverage of at least 1 - alpha at every sample size,
    independent of planned_n. A bounded continuous outcome is insufficient.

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
    if binary_bounds is not None:
        return _binary_sequence(mean, sd, n, alpha, binary_bounds)
    if sd == 0:
        return -inf, inf
    penalty = -2 * log(alpha)
    rho2 = (penalty + log1p(penalty)) / planned_n
    t = n * rho2
    width = sd * sqrt((1 + 1 / t) * (penalty + log1p(t)) / n)
    return float(mean - width), float(mean + width)
