"""Finite-population simulations. Exclude oracle columns y0 and y1 from fits."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.special import expit

from ..core.contracts import CrossSection, Mean, Panel, Series, Trial
from ..core.errors import DataProblem
from ..core.i18n import tr
from ..core.registry import method

Array = NDArray[Any]
_REF = ("doi:10.1080/01621459.1986.10478354",)


@dataclass(frozen=True)
class Simulated:
    """Observed contract and finite-sample causal targets."""

    data: Trial | Panel | Series | CrossSection
    truth: Mapping[str, float]


def _require(valid: bool, field: str) -> None:
    if not valid:
        raise DataProblem(tr("sim.invalid", field=field))


def _observe(
    y0: Array, y1: Array, d: Array, **columns: Any
) -> tuple[pd.DataFrame, dict[str, float]]:
    d = d.astype(bool)
    _require(bool(d.any() and not d.all()), "treatment")
    delta = y1 - y0
    frame = pd.DataFrame(dict(y=np.where(d, y1, y0), y0=y0, y1=y1, d=d.astype(int), **columns))
    return frame, {
        "ATE": float(delta.mean()),
        "ATT": float(delta[d].mean()),
        "total": float(delta[d].sum()),
    }


def _ar(rng: np.random.Generator, n: int, periods: int, rho: float) -> Array:
    _require(abs(rho) < 1, "|rho| < 1")
    e = rng.normal(size=(n, periods))
    e[:, 1:] *= np.sqrt(1 - rho * rho)
    for t in range(1, periods):
        e[:, t] += rho * e[:, t - 1]
    return e


@method(
    id="sim.trial",
    kind="model",
    coverage=("test_sim.py::test_targets",),
    needs=Trial,
    references=_REF,
    assumptions=("random_assignment",),
)
def trial(
    n: int = 1000,
    *,
    effect: float = 0.2,
    heterogeneity: float = 0,
    delay: float = 0,
    clusters: int | None = None,
    seed: int = 0,
) -> Simulated:
    """Randomize units or clusters and censor late conversions.

    Add effect + heterogeneity * X to mature Y. Exponential delays are
    observed through one time unit in both potential outcomes.

    Examples
    --------
    >>> len(trial(n=10).data.data)
    10
    """
    k = n if clusters is None else clusters
    _require(2 <= k <= n and delay >= 0, "2 <= clusters <= n, delay >= 0")
    rng = np.random.default_rng(seed)
    group = np.arange(n) % k
    d = rng.permutation(k)[group] < k // 2
    x = rng.normal(size=n)
    base = 10 + x + rng.normal(size=n)
    if clusters is not None:
        base += rng.normal(size=k)[group]
    full = base + effect + heterogeneity * x
    lag = rng.exponential(delay, n)
    f, truth = _observe(
        base * (lag <= 1), full * (lag <= 1), d, x=x, unit=np.arange(n), lag=lag, cluster=group
    )
    truth["mature_ATT"] = float((full - base)[d].mean())
    data = Trial(
        f, "d", 0, (Mean("y", "y", ("x",)),), unit="unit", cluster="cluster" if clusters else None
    )
    return Simulated(data, truth)


@method(
    id="sim.panel",
    kind="model",
    coverage=("test_sim.py::test_targets",),
    needs=Panel,
    references=("arXiv:1803.09015", "arXiv:2007.04267"),
    assumptions=("additive_trends",),
)
def panel(
    n: int = 40,
    periods: int = 60,
    *,
    effect: float = 1,
    heterogeneity: float = 0,
    rho: float = 0,
    violation: float = 0,
    selection: float = 0,
    carryover: int = 0,
    switchback: bool | None = None,
    start: int | None = None,
    treated: int | None = None,
    staggered: bool = True,
    dynamic: float = 0,
    anticipation: int = 0,
    seed: int = 0,
) -> Simulated:
    """Assign earlier starts to higher selection * X plus independent noise.

    Untreated outcomes have unit and time effects, stationary AR(1) errors
    and a differential slope of violation per period. Consecutive two-period
    blocks alternate in switchback mode (default for positive carryover). A launch can start affecting Y
    early and each active block persists for carryover periods after shutoff.
    ATT averages active cells against the never-exposed trajectory.

    Examples
    --------
    >>> panel(n=8,periods=12).data.arrays().Y.shape
    (8, 12)
    """
    first = periods // 2 if start is None else start
    k = n // 2 if treated is None else treated
    _require(
        0 < k <= n
        and 1 <= first < periods
        and 0 <= carryover < periods
        and 0 <= anticipation <= first,
        "treated, start, carryover, anticipation",
    )
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    rank = np.argsort(np.argsort(-selection * x + rng.normal(size=n)))
    offset = rank * max(1, (periods - first) // 2) // k if staggered else np.zeros(n, int)
    g = np.where(rank < k, first + offset, np.inf)
    t = np.arange(periods)
    age = t - g[:, None]
    switches = carryover > 0 if switchback is None else switchback
    d, active = _schedule(age, switches, carryover, anticipation)
    y0 = 10 + x[:, None] + 0.1 * t + _ar(rng, n, periods, rho) + violation * (rank < k)[:, None] * t
    y1 = y0 + effect + heterogeneity * x[:, None] + dynamic * np.maximum(age, 0)
    return _panel_sample(x, g, y0, y1, d, active, switches)


def _schedule(
    age: Array, switchback: bool, carryover: int, anticipation: int
) -> tuple[Array, Array]:
    d = age >= 0
    if switchback:
        d &= (np.maximum(0, age) // 2 % 2) == 0
    active = d.copy()
    for lag in range(1, carryover + 1):
        active[:, lag:] |= d[:, :-lag]
    active |= (age < 0) & (age >= -anticipation)
    return d, active


def _panel_sample(
    x: Array, g: Array, y0: Array, y1: Array, d: Array, active: Array, switchback: bool
) -> Simulated:
    n, periods = d.shape
    t = np.arange(periods)
    f, truth = _observe(
        y0.ravel(),
        y1.ravel(),
        d.ravel(),
        unit=np.repeat(np.arange(n), periods),
        t=np.tile(t, n),
        x=np.repeat(x, periods),
    )
    f["y"] = np.where(active, y1, y0).ravel()
    truth["path_total"] = float((f.y - f.y0).sum())
    if not switchback:
        f["g"] = np.repeat(g, periods)
    data = Panel(
        f,
        "unit",
        "t",
        "y",
        cohort=None if switchback else "g",
        treated="d" if switchback else None,
        covariates=("x",),
    )
    return Simulated(data, truth)


@method(
    id="sim.series",
    kind="model",
    coverage=("test_sim.py::test_targets",),
    needs=Series,
    references=_REF,
    assumptions=("stable_control",),
)
def series(
    n: int = 120,
    *,
    start: int | None = None,
    effect: float = 1,
    heterogeneity: float = 0,
    rho: float = 0,
    violation: float = 0,
    seed: int = 0,
) -> Simulated:
    """Add a post-launch shift to a trend with a shared Gaussian donor.

    Violation adds a proportional shock to the observed donor at launch.

    Examples
    --------
    >>> series().data.start
    60
    """
    start = n // 2 if start is None else start
    _require(0 < start < n, "0 < start < n")
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    d = t >= start
    x = rng.normal(size=n)
    base = 10 + 0.05 * t + x + _ar(rng, 1, n, rho)[0]
    f, truth = _observe(
        base, base + effect + heterogeneity * x, d, t=t, control=(10 + x) * (1 + violation * d)
    )
    return Simulated(Series(f, "t", "y", start, controls=("control",)), truth)


@method(
    id="sim.cross_section",
    kind="model",
    coverage=("test_sim.py::test_targets",),
    needs=CrossSection,
    references=_REF,
    assumptions=("logistic_selection",),
)
def cross_section(
    n: int = 1000,
    *,
    effect: float = 1,
    heterogeneity: float = 0,
    selection: float = 1,
    violation: float = 0,
    instrument: float = 0,
    seed: int = 0,
) -> Simulated:
    """Use logistic selection with a randomized binary instrument.

    Violation loads a hidden common cause into treatment and outcome.
    Monotone compliance uses the same uniform draw in both instrument arms.

    Examples
    --------
    >>> round(cross_section().truth["ATE"], 5)
    1.0
    """
    _require(n >= 2, "n >= 2")
    rng = np.random.default_rng(seed)
    x, u, e = rng.normal(size=(3, n))
    z = rng.integers(2, size=n)
    v = rng.random(n)
    score = selection * x + violation * u
    a, b = v < expit(score), v < expit(score + instrument)
    d = np.where(z, b, a)
    base = x + violation * u + e
    f, truth = _observe(base, base + effect + heterogeneity * x, d, x=x, z=z)
    if (a != b).any():
        truth["LATE"] = float((f.y1 - f.y0)[a != b].mean())
    return Simulated(
        CrossSection(f, "y", "d", ("x",), instruments=("z",) if instrument else ()), truth
    )


@method(
    id="sim.threshold",
    kind="model",
    coverage=("test_sim.py::test_targets",),
    needs=CrossSection,
    references=_REF,
    assumptions=("continuous_baseline",),
)
def threshold(
    n: int = 1000,
    *,
    effect: float = 1,
    heterogeneity: float = 0,
    cutoff: float = 0,
    violation: float = 0,
    fuzzy: float = 0,
    seed: int = 0,
) -> Simulated:
    """Generate a discontinuity with uniform scores centered on cutoff.

    A fraction fuzzy of eligible units never complies. Violation adds
    a baseline jump. RD compares conditional potential means at cutoff.

    Examples
    --------
    >>> threshold().truth["RD"]
    1.0
    """
    _require(n >= 2 and 0 <= fuzzy < 1, "n >= 2, 0 <= fuzzy < 1")
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, n)
    d = (x >= 0) & (rng.random(n) >= fuzzy)
    base = x + x * x + rng.normal(size=n) + violation * (x >= 0)

    def potential(score: Array, baseline: Array) -> Array:
        return baseline + effect + heterogeneity * score

    f, truth = _observe(base, potential(x, base), d, x=x + cutoff)
    zero = np.zeros(1)
    truth["RD"] = float((potential(zero, zero) - zero)[0])
    return Simulated(CrossSection(f, "y", "d", running="x", cutoff=cutoff), truth)


@method(
    id="sim.market",
    kind="model",
    coverage=("test_sim.py::test_targets",),
    needs=Trial,
    references=("arXiv:2012.08724",),
    assumptions=("proportional_rationing",),
)
def market(
    n: int = 3000,
    *,
    lift: float = 0.1,
    capped: float = 0.7,
    shared_budget: bool = True,
    seed: int = 0,
) -> Simulated:
    """Split traffic equally with proportional rationing under a shared cap.

    Each advertiser contributes a pair of half-market observations.
    Full-market potentials use independent demand shocks. Relative truth
    is the ratio of aggregate full-market spends minus one. Absolute
    ATT is the difference per half-market observation.

    Examples
    --------
    >>> len(market(n=10).data.data)
    20
    """
    _require(n > 0 and 0 <= capped <= 1 and lift >= -1, "n > 0, capped, lift")
    rng = np.random.default_rng(seed)
    budget = rng.lognormal(3, 1, n)
    demand = budget * np.where(
        rng.random(n) < capped, rng.uniform(1.2, 3, n), rng.uniform(0.2, 0.8, n)
    )
    noise = rng.lognormal(0, 0.1, (4, n))
    a, b = demand / 2 * noise[0], demand / 2 * (1 + lift) * noise[1]
    share = np.minimum(1, budget / (a + b))
    shared = np.concatenate((a * share, b * share))
    split = np.minimum(np.concatenate((a, b)), np.tile(budget / 2, 2))
    y1 = np.minimum(demand * (1 + lift) * noise[2], budget)
    y0 = np.minimum(demand * noise[3], budget)
    f = pd.DataFrame(
        {
            "y": shared if shared_budget else split,
            "split": split,
            "shared": shared,
            "d": np.repeat([0, 1], n),
            "advertiser": np.tile(np.arange(n), 2),
            "budget": np.tile(budget, 2),
            "allocation": np.tile(budget / 2, 2),
            "traffic": 0.5,
            "y0": np.tile(y0 / 2, 2),
            "y1": np.tile(y1 / 2, 2),
        }
    )
    truth = {
        "relative": float(y1.sum() / y0.sum() - 1),
        "ATT": float((y1 - y0).mean() / 2),
        "total": float((y1 - y0).sum()),
    }
    return Simulated(Trial(f, "d", 0, (Mean("y", "y"), Mean("split", "split"))), truth)
