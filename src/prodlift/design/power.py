"""Two-sided power for independent groups."""

import math
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq
from scipy.stats import nct, norm, t

from ..core._tables import invalid
from ..core.contracts import Mean, Ratio, Trial
from ..core.registry import method

Metric = float | Mean | Ratio
Distribution = Literal["normal", "t"]


def scores(metric: Mean | Ratio, history: Trial) -> NDArray[np.float64]:
    """Linearize a ratio of totals around the historical pooled ratio."""
    rows = history.rows("design")
    if metric not in history.metrics:
        raise invalid("metric")
    if isinstance(metric, Mean):
        return np.asarray(rows[metric.column], dtype=float)
    x = rows[metric.numerator].to_numpy(dtype=float)
    y = rows[metric.denominator].to_numpy(dtype=float)
    if y.mean() <= 0:
        raise invalid("denominator")
    return np.asarray((x - y * (x.mean() / y.mean())) / y.mean(), dtype=float)


def _scale(
    metric: Metric,
    history: Trial | None,
    allocation: float,
    r2: float,
    cluster_size: int,
    icc: float,
) -> float:
    if isinstance(metric, (Mean, Ratio)):
        if history is None or len(history.rows("design")) < 2:
            raise invalid("history")
        sd = float(scores(metric, history).std(ddof=1))
    else:
        sd = float(metric)
    if not (
        0 < sd < math.inf
        and 0 < allocation < math.inf
        and 0 <= r2 < 1
        and cluster_size >= 1
        and 0 <= icc <= 1
    ):
        raise invalid("sd, allocation, r2, cluster_size, icc")
    return sd * math.sqrt((1 + 1 / allocation) * (1 - r2) * (1 + (cluster_size - 1) * icc))


def _power(
    n: float,
    delta: float,
    alpha: float,
    allocation: float,
    cluster_size: int,
    distribution: Distribution,
) -> float:
    shift = delta * math.sqrt(n)
    if distribution == "normal":
        z = norm.isf(alpha / 2)
        return float(norm.sf(z - shift) + norm.cdf(-z - shift))
    df = n * (1 + allocation) / cluster_size - 2
    q = t.isf(alpha / 2, df)
    return float(nct.sf(q, df, shift) + nct.cdf(-q, df, shift))


_SOURCE = (
    "https://www.statsmodels.org/stable/generated/statsmodels.stats.power.TTestIndPower.html",
)


@method(
    id="design.sample_size",
    needs=Trial,
    kind="diagnostic",
    references=_SOURCE,
    assumptions=("independent_groups",),
    coverage=("test_design.py::test_power",),
    tier="validated",
)
def sample_size(
    metric: Metric,
    effect: float,
    power: float = 0.8,
    *,
    history: Trial | None = None,
    alpha: float = 0.05,
    allocation: float = 1.0,
    r2: float = 0.0,
    cluster_size: int = 1,
    icc: float = 0.0,
    distribution: Distribution = "normal",
) -> float:
    """Return continuous control units for a two-sided absolute difference.

    Supply a unit SD or a metric and representative history. Assume common
    variance, treatment/control size ratio allocation, CUPED residual fraction
    1-r2 and equal independent clusters with residual correlation icc.
    Round up whole clusters in each arm. The t model needs two per arm.

    Examples
    --------
    >>> round(sample_size(1., .1), 2)
    1569.77
    """
    if not (
        0 < alpha < power < 1 and 0 < abs(effect) < math.inf and distribution in ("normal", "t")
    ):
        raise invalid("alpha, power, effect, distribution")
    delta = abs(effect) / _scale(metric, history, allocation, r2, cluster_size, icc)

    def gap(n: float) -> float:
        return _power(n, delta, alpha, allocation, cluster_size, distribution) - power

    low = 2 * cluster_size / min(1.0, allocation) if distribution == "t" else 0.0
    if low and gap(low) > 0:
        raise invalid("effect (t)")
    high = max(low * 2, ((norm.isf(alpha / 2) + norm.ppf(power)) / delta) ** 2 * 2)
    while gap(high) < 0:
        high *= 2
    return float(brentq(gap, low, high))


@method(
    id="design.mde",
    needs=Trial,
    kind="diagnostic",
    references=_SOURCE,
    assumptions=("independent_groups",),
    coverage=("test_design.py::test_power",),
    tier="validated",
)
def mde(
    metric: Metric,
    n: float,
    power: float = 0.8,
    *,
    history: Trial | None = None,
    alpha: float = 0.05,
    allocation: float = 1.0,
    r2: float = 0.0,
    cluster_size: int = 1,
    icc: float = 0.0,
    distribution: Distribution = "normal",
) -> float:
    """Invert two-sided normal or noncentral t power for n control units.

    Uses the same common variance and equal cluster assumptions as sample_size.

    Examples
    --------
    >>> round(mde(1., 1570), 3)
    0.1
    """
    if not (0 < alpha < power < 1 and 0 < n < math.inf and distribution in ("normal", "t")):
        raise invalid("alpha, power, n, distribution")
    scale = _scale(metric, history, allocation, r2, cluster_size, icc)
    if distribution == "t" and n * min(1.0, allocation) < 2 * cluster_size:
        raise invalid("n (t)")

    def gap(shift: float) -> float:
        return (
            _power(n, shift / math.sqrt(n), alpha, allocation, cluster_size, distribution) - power
        )

    upper = 4.0
    while gap(upper) < 0:
        upper *= 2
    return float(brentq(gap, 0.0, upper) * scale / math.sqrt(n))
