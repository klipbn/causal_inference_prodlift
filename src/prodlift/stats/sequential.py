"""Time-uniform inference for a running mean."""

from math import isclose, isfinite, lgamma, log, log1p, pi, sqrt

from prodlift.core.errors import invalid_data


def _binary_width(mean: float, sd: float, n: int, alpha: float) -> float:
    """Enclose the Jeffreys beta-binomial mixture CS (Ville's inequality)."""
    k = round(n * mean)
    p = k / n
    v = p * (1 - p)
    # Both population and sample conventions occur in running summaries.
    if not isclose(mean, p) or not (
        isclose(sd**2, v) or (n > 1 and isclose(sd**2, v * n / (n - 1)))
    ):
        return 0.0
    log_mix = lgamma(k + 0.5) + lgamma(n - k + 0.5) - lgamma(n + 1) - log(pi)
    log_mle = k * log(p) + (n - k) * log1p(-p) if 0 < k < n else 0.0
    # Accepted q satisfy KL(p || q) <= b. Integrating the KL derivative
    # along p + t*(q-p) and applying Jensen with density 2t gives
    # KL >= d² / (2v + 4|1-2p|d/3), d = |q-p|. Invert this quadratic.
    b = (log_mle - log_mix - log(alpha)) / n
    a = 2 * abs(1 - 2 * p) * b / 3
    return a + sqrt(a * a + 2 * v * b) + abs(mean - p)


def confidence_sequence(
    mean: float, sd: float, n: int, *, alpha: float, planned_n: int
) -> tuple[float, float]:
    """Return the two-sided asymptotic Gaussian mixture sequence (arXiv:2103.06476).

    Assumes independent identically distributed observations with finite
    positive variance. Pass the running standard deviation, not the standard
    error. Fix planned_n before monitoring. With estimated variance the
    guarantee is asymptotic and early looks may be unreliable.

    For iid Bernoulli observations (SD with ddof 0 or 1), widen to contain
    the Jeffreys mixture sequence at every look. This gives finite-sample
    simultaneous coverage of at least 1 - alpha for binary data. Other
    distributions with matching summaries also receive the wider interval.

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
    if 0 <= mean <= 1 and sd < 1:
        width = max(width, _binary_width(mean, sd, n, alpha))
    return float(mean - width), float(mean + width)
