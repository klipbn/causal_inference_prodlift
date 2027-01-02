"""Switchback allocation and conditional power for stable exposures."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.stats import norm

from ..core.contracts import Panel
from ..core.errors import DataProblem
from ..core.i18n import _localized, tr
from ..core.registry import method

Float = NDArray[np.float64]
Schedule = NDArray[np.bool_]


@dataclass(frozen=True)
class SwitchbackDesign:
    """Cluster-by-period assignments with zero-based randomization starts.

    Rows follow the first occurrence of each cluster in Panel.arrays().
    MDE and its density floor are in outcome units, absent without history
    or when no within-cluster contrast survives washout.

    Examples
    --------
    >>> design(8, 2, 2).schedule.shape
    (2, 8)
    """

    schedule: Schedule
    block: int
    mde: float | None
    floor: float | None
    n_blocks: int
    starts: tuple[int, ...]
    assignment: Literal["balanced", "random"]
    reason: str | None

    def summary(self, lang: str | None = None) -> str:
        """Describe the result in the requested language."""
        missing = tr("summary.missing", lang)
        return tr(
            "summary.switch",
            lang,
            n=self.n_blocks,
            block=self.block,
            mde=missing if self.mde is None else _localized(self.mde, ".4g", lang),
            floor=missing if self.floor is None else _localized(self.floor, ".4g", lang),
        )


def _starts(
    periods: int, clusters: int, m: int, count: int | None, lang: str | None
) -> tuple[int, ...]:
    values = (periods, clusters, m) if count is None else (periods, clusters, m, count)
    if (
        any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) for v in values)
        or clusters < 1
        or m < 0
    ):
        raise DataProblem(tr("switchback.grid", lang))
    if count is None:
        count = periods // max(m, 1) - (2 if m else 0)
    if count < 2 or periods < count * max(m, 1) + 2 * m:
        raise DataProblem(tr("switchback.grid", lang))
    # Theorem 2 adds one washout window to each boundary block.
    return (0, *(int(m + i * (periods - 2 * m) // count) for i in range(1, count)))


def _components(history: Panel, clusters: int, lang: str | None) -> tuple[Float, Float, Float]:
    if not isinstance(history, Panel):
        raise DataProblem(tr("switchback.history", lang))
    a = history.arrays()
    y = a.Y
    codes, labels = pd.factorize(a.clusters)
    if (
        len(labels) != clusters
        or y.shape[1] < 3
        or not np.isfinite(y).all()
        or not (a.weights == a.weights[:, [0]]).all()
        or not (a.weights > 0).all()
    ):
        raise DataProblem(tr("switchback.history", lang))
    t = np.arange(y.shape[1], dtype=float)
    t -= t.mean()
    residual = y - y.mean(axis=1, keepdims=True)
    residual -= (residual * t).sum(axis=1, keepdims=True) * t / (t * t).sum()
    df = len(t) - 2
    w = a.weights[:, 0]
    mass = np.asarray(np.bincount(codes, weights=w), dtype=np.float64)
    share = w / mass[codes]
    means = np.zeros((clusters, len(t)))
    np.add.at(means, codes, share[:, None] * residual)
    total = (means**2).sum(axis=1) / df
    concentration = np.bincount(codes, weights=share**2)
    # Within-cell scatter identifies independent noise only with replication.
    scatter = np.bincount(codes, weights=share * ((residual - means[codes]) ** 2).sum(axis=1) / df)
    micro = np.divide(
        scatter * concentration,
        1 - concentration,
        out=total.copy(),
        where=concentration < 1,
    )
    return mass, np.maximum(total - micro, 0), micro


def _budget_pairs(mass: Float) -> int:
    """Return ceil(J/J_eff) for severe imbalance, zero below the threshold."""
    # Binary floats have power-of-two denominators. A common scale cancels
    # in J/J_eff and keeps both discontinuities exact under permutations.
    ratios = [float(value).as_integer_ratio() for value in mass]
    scale = max(d for _, d in ratios)
    weights = [n * (scale // d) for n, d in ratios]
    numerator = len(weights) * sum(w * w for w in weights)
    denominator = sum(weights) ** 2
    if 2 * numerator < 3 * denominator:
        return 0
    return -(-numerator // denominator)


def _power(
    components: tuple[Float, Float, Float],
    schedule: Schedule,
    starts: tuple[int, ...],
    m: int,
    level: float,
    lang: str | None,
) -> tuple[float | None, float | None, str | None]:
    mass, macro, micro = components
    time = np.arange(schedule.shape[1])
    changes = np.diff(schedule, axis=1, prepend=schedule[:, [0]])
    last = np.maximum.accumulate(np.where(changes, time, 0), axis=1)
    stable = time - last >= m
    p = (schedule * stable).sum(1, keepdims=True) / stable.sum(1, keepdims=True)
    x = (schedule - p) * stable
    denom = float((mass[:, None] * x**2).sum())
    if not denom:
        return None, None, tr("switchback.contrast", lang)
    coefficients = x * (mass[:, None] / denom)
    # Aggregate the contrast before squaring for shocks shared within a block.
    sums = np.add.reduceat(coefficients, starts, axis=1)
    common = float((macro[:, None] * sums**2).sum())
    independent = float((micro[:, None] * coefficients**2).sum())
    z = float(norm.ppf(0.5 + level / 2) + norm.ppf(0.8))
    reason = tr("switchback.imbalance", lang) if np.ptp(mass) > 0 else None
    return z * (common + independent) ** 0.5, z * common**0.5, reason


@method(
    id="switchback.design",
    needs=Panel,
    kind="model",
    tier="validated",
    designs=("random",),
    assumptions=("bounded carryover", "independent cluster-block shocks", "linear baseline trends"),
    references=("arXiv:2009.00148", "arXiv:2606.03012"),
    coverage=("test_switchback_design.py::test_switchback_power",),
)
def design(
    periods: int,
    clusters: int,
    carryover: int,
    history: Panel | None = None,
    *,
    assignment: Literal["balanced", "random"] = "balanced",
    n_blocks: int | None = None,
    level: float = 0.95,
    seed: int = 0,
    lang: str | None = None,
) -> SwitchbackDesign:
    """Plan a switchback for 80% power against a two-sided normal test.

    Parameters
    ----------
    periods, clusters, carryover
        Horizon, independent markets and maximum persistence in periods.
    history
        Complete baseline Panel. Each time measures one independent market
        shock. Constant unit weights represent volumes. Replicate units per
        cluster separate iid noise from shocks, singletons assume iid period noise.
    assignment
        Independent fair coins or equal block counts within each market
        (random extra arm for odd counts).
    n_blocks
        Optional fixed randomization budget. Default follows Theorem 2 of
        arXiv:2009.00148, distributing leftover periods across blocks.
        With shared shocks and severe imbalance (loss of at least a third
        of effective markets, J_eff = 1/sum(volume_share**2) <= 2J/3), default to
        a fixed-assignment comparison across horizons. Budget ceil(J / J_eff)
        pairs of blocks, limited by feasibility. With equal exposure and
        homogeneous shared variance the threshold means at least 50%
        higher variance. The budget offsets the 1+CV² penalty relative
        to one pair in equal markets. This reference precision is a planning
        convention. Doubling days can leave MDE near the floor when the
        number of randomizations stays fixed and shared shocks dominate. Specify
        n_blocks for the expected number of independent assignments.

    Notes
    -----
    After linear detrending, fit a common slope with market intercepts on
    periods stable for m lags. Assume constant effects and no anticipation.
    For WLS contrast c, variance is sum of squared block sums times shared
    variance plus sum of squared coefficients times iid variance. This
    conditional version of arXiv:2606.03012 gives the 1+CV² penalty for
    equal exposure patterns. The floor removes iid noise at fixed assignments.
    New independent blocks reduce it. Block is the nominal interior length.

    Examples
    --------
    >>> design(24, 4, 2).n_blocks
    10
    """
    starts, parts, sensitivity = _block_plan(periods, clusters, carryover, history, n_blocks, lang)
    k = len(starts)
    schedule = _schedule(periods, clusters, starts, assignment, level, seed, lang)
    power = _design_power(parts, schedule, starts, carryover, level, lang, sensitivity)
    block = (periods - 2 * carryover) // k
    return SwitchbackDesign(schedule, block, power[0], power[1], k, starts, assignment, power[2])


def _block_plan(
    periods: int,
    clusters: int,
    carryover: int,
    history: Panel | None,
    n_blocks: int | None,
    lang: str | None,
) -> tuple[tuple[int, ...], tuple[Float, Float, Float] | None, bool]:
    starts = _starts(periods, clusters, carryover, n_blocks, lang)
    components = None if history is None else _components(history, clusters, lang)
    sensitivity = False
    if components is not None and n_blocks is None:
        mass, macro, _ = components
        pairs = _budget_pairs(mass) if np.any(macro > 0) else 0
        if pairs:
            count = 2 * min(pairs, len(starts) // 2)
            starts = _starts(periods, clusters, carryover, count, lang)
            sensitivity = True
    return starts, components, sensitivity


def _schedule(
    periods: int,
    clusters: int,
    starts: tuple[int, ...],
    assignment: str,
    level: float,
    seed: int,
    lang: str | None,
) -> Schedule:
    k = len(starts)
    if assignment not in ("balanced", "random") or not 0 < level < 1:
        raise DataProblem(tr("switchback.options", lang))
    rng = np.random.default_rng(seed)
    if assignment == "balanced":
        counts = k // 2 + (k % 2) * rng.integers(2, size=(clusters, 1))
        draws = rng.permuted(np.arange(k) < counts, axis=1)
    else:
        draws = rng.random((clusters, k)) < 0.5
    return np.repeat(draws, np.diff((*starts, periods)), axis=1)


def _design_power(
    components: tuple[Float, Float, Float] | None,
    schedule: Schedule,
    starts: tuple[int, ...],
    carryover: int,
    level: float,
    lang: str | None,
    sensitivity: bool,
) -> tuple[float | None, float | None, str | None]:
    power: tuple[float | None, float | None, str | None] = (None, None, None)
    if components is not None:
        power = _power(components, schedule, starts, carryover, level, lang)
        if sensitivity and power[0] is not None:
            power = power[0], power[1], tr("switchback.budget", lang)
    return power
