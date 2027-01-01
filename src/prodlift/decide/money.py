"""Independent input distributions and Gaussian effect propagation."""

from dataclasses import astuple, dataclass
from math import exp, expm1, isfinite, log, nan, pi, sqrt

import numpy as np
from numpy.typing import NDArray
from scipy.special import ndtr, ndtri

from ..core.effect import Effect
from ..core.errors import DataProblem
from ..core.i18n import tr
from ..core.registry import method


@dataclass(frozen=True)
class Normal:
    mean: float
    sd: float


@dataclass(frozen=True)
class Uniform:
    low: float
    high: float


@dataclass(frozen=True)
class Triangular:
    low: float
    mode: float
    high: float


_Input = float | Normal | Uniform | Triangular
_Array = NDArray[np.float64]


@dataclass(frozen=True)
class Decision:
    """Independent economic inputs in one currency, with a one-time cost."""

    unit_value: _Input
    scale: _Input
    cost: _Input = 0.0
    horizon: int = 1
    half_life: float | None = None
    min_effect: float = 0.0
    max_loss: float | None = None
    currency: str = "RUB"

    def __post_init__(self) -> None:
        if (
            not isinstance(self.horizon, int)
            or self.horizon < 1
            or not isfinite(self.min_effect)
            or self.half_life is not None
            and not 0 < self.half_life < np.inf
            or self.max_loss is not None
            and not 0 <= self.max_loss < np.inf
        ):
            raise DataProblem(tr("decision.invalid"))


@dataclass(frozen=True)
class Money:
    """Net proceeds. Expected loss includes zero loss on profitable draws."""

    p10: float
    p50: float
    p90: float
    prob_positive: float
    prob_worth: float
    breakeven_effect: float
    expected_loss: float
    draws: _Array


def _sample(x: _Input, rng: np.random.Generator, n: int) -> float | _Array:
    if isinstance(x, (Normal, Uniform, Triangular)):
        if all(map(isfinite, astuple(x))):
            if isinstance(x, Normal) and x.sd >= 0:
                return rng.normal(x.mean, x.sd, n) if x.sd else x.mean
            if isinstance(x, Uniform) and x.low <= x.high:
                return rng.uniform(x.low, x.high, n) if x.low < x.high else x.low
            if isinstance(x, Triangular) and x.low <= x.mode <= x.high:
                return rng.triangular(x.low, x.mode, x.high, n) if x.low < x.high else x.low
    elif isfinite(x):
        return float(x)
    raise DataProblem(tr("decision.invalid"))


def _se(effect: Effect) -> float:
    # A local standard error cannot summarize disjoint or unbounded uncertainty.
    parts = effect.meta.get("ar", (effect.absolute[1:],))
    if len(parts) != 1 or not all(map(isfinite, parts[0])) or parts[0][0] > parts[0][1]:
        return nan
    if effect.se is not None:
        return effect.se if isfinite(effect.se) and effect.se >= 0 else nan
    _, lo, hi = effect.absolute
    if 0 < effect.level < 1 and lo <= hi and isfinite(hi - lo):
        return float((hi - lo) / (-2 * ndtri((1 - effect.level) / 2)))
    return nan


def _exact(mu: float, sd: float, worth: float, threshold: float, values: _Array) -> Money:
    if sd:
        z = mu / sd
        prob = float(ndtr(z))
        loss = max(0.0, sd * exp(-0.5 * z * z) / sqrt(2 * pi) - mu * ndtr(-z))
    else:
        prob = float(mu > 0)
        loss = max(0.0, -mu)
    width = sd * ndtri(0.9)
    return Money(mu - width, mu, mu + width, prob, worth, threshold, loss, values)


@method(
    id="decide.money",
    needs=Effect,
    kind="model",
    tier="validated",
    assumptions=("decision.money_assumption",),
    references=("https://www.itl.nist.gov/div898/handbook/eda/section3/eda3661.htm",),
    coverage=("test_decide.py::test_net_interval",),
)
def money(effect: Effect, decision: Decision, *, draws: int = 20_000, seed: int = 0) -> Money:
    """Project net proceeds assuming independent inputs and Gaussian uncertainty.

    Multiply effect by value, scale and discounted duration, then subtract cost.
    Fixed inputs use exact normal summaries. Otherwise break-even is the median
    finite cost per discounted unit. Unknown uncertainty yields no draws.

    Examples
    --------
    >>> from prodlift import Effect, Interval
    >>> money(Effect("did", "y", "ATT", Interval(2,2,2)), Decision(3,4)).p50
    24.0
    """
    if not isinstance(draws, int) or draws < 1:
        raise DataProblem(tr("decision.invalid"))
    rng = np.random.default_rng(seed)
    d = decision
    u, s, c = (_sample(x, rng, draws) for x in (d.unit_value, d.scale, d.cost))
    h = float(d.horizon)
    if d.half_life is not None:
        rate = -log(2) / d.half_life
        h = expm1(rate * h) / expm1(rate)
    factor = u * s * h
    ratios = np.divide(c, factor, out=np.full(draws, nan), where=np.asarray(factor) != 0)
    valid = ratios[np.isfinite(ratios)]
    threshold = float(np.median(valid)) if valid.size else nan
    v = effect.absolute.value
    se = _se(effect)
    if not isfinite(se) or not isfinite(v):
        return Money(nan, nan, nan, nan, nan, threshold, nan, np.empty(0))
    values = rng.normal(v, se, draws) * u * s * h - c
    worth = float(ndtr((v - d.min_effect) / se)) if se else float(v >= d.min_effect)
    if isinstance(factor, float) and isinstance(c, float):
        return _exact(float(v * u * s * h - c), abs(factor) * se, worth, threshold, values)
    lo, mid, hi = np.quantile(values, [0.1, 0.5, 0.9])
    return Money(
        lo,
        mid,
        hi,
        float(np.mean(values > 0)),
        worth,
        threshold,
        float(np.maximum(-values, 0).mean()),
        values,
    )
