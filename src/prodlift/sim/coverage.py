"""Repeated sampling with deterministic, independent random streams."""

from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from inspect import signature
from multiprocessing import get_context
from typing import Any

import numpy as np

from ..core.effect import Effect, Interval
from ..core.errors import DataProblem
from ..core.i18n import tr
from ..core.registry import method as register
from .generators import Simulated

Estimator = Callable[..., Effect | Interval]
Factory = Callable[..., Simulated]
Row = tuple[float, bool, bool, bool, float, float | None]


@dataclass(frozen=True)
class CoverageReport:
    """Rates over successful draws. Undefined summaries are None."""

    bias: float | None
    rmse: float | None
    coverage: float | None
    size: float | None
    power: float | None
    width: float | None
    failures: int
    mean_se: float | None
    runs: int


def _draw(
    pair: tuple[int, int], *, method: Estimator, make: Factory, truth: str, seeded: bool
) -> Row | None:
    try:
        sample = make(seed=pair[0])
        target = sample.truth[truth]
        result = method(sample.data, seed=pair[1]) if seeded else method(sample.data)
        se = p = None
        if isinstance(result, Effect):
            bounds = (
                result.relative
                if truth == "relative"
                else result.total
                if truth == "total"
                else result.absolute
            )
            if bounds is None or result.level != 0.95:
                return None
            if bounds is result.absolute:
                se, p = result.se, result.p_value
        else:
            bounds = result
        value, low, high = bounds
        if not np.isfinite([target, value, low, high]).all() or high < low:
            return None
        if se is not None and (not np.isfinite(se) or se < 0):
            return None
        if p is not None and not 0 <= p <= 1:
            return None
        reject = p < 0.05 if p is not None else not low <= 0 <= high
        return value - target, low <= target <= high, target == 0, reject, high - low, se
    except Exception:  # noqa: BLE001 - isolate failures of user-supplied estimators
        return None


def _mean(values: list[Any]) -> float | None:
    return float(np.mean(values)) if values else None


@register(
    id="sim.coverage",
    needs=Simulated,
    kind="diagnostic",
    tier="validated",
    coverage=("test_sim.py::test_gaussian_series",),
    references=("doi:10.1002/sim.8086",),
    assumptions=("independent_draws",),
)
def coverage(
    method: Estimator,
    make: Factory,
    *,
    runs: int = 1000,
    truth: str = "ATT",
    seed: int = 0,
    jobs: int = 1,
) -> CoverageReport:
    """Measure bias, root mean squared error and 95% interval coverage.

    make(seed=...) returns a fresh simulation. method(data) returns an
    Effect or Interval and receives an independent seed if declared.
    For parallel execution use importable functions or their partials.
    Size and power condition on zero and nonzero truth respectively.
    Use the two-sided p-value when available, otherwise interval exclusion.
    Exceptions and invalid estimates count as failures.

    Examples
    --------
    >>> from prodlift.sim import trial
    >>> coverage(lambda data: Interval(0,-1,1),trial,runs=2).coverage
    1.0
    """
    if runs < 1 or jobs < 1:
        raise DataProblem(tr("sim.invalid", field="runs, jobs >= 1"))
    draw = partial(
        _draw, method=method, make=make, truth=truth, seeded="seed" in signature(method).parameters
    )
    pairs = [
        (int(a), int(b))
        for a, b in (
            s.generate_state(2, dtype=np.uint64) for s in np.random.SeedSequence(seed).spawn(runs)
        )
    ]
    if jobs == 1:
        rows = list(map(draw, pairs))
    else:
        with ProcessPoolExecutor(min(jobs, runs), mp_context=get_context("spawn")) as pool:
            rows = list(pool.map(draw, pairs, chunksize=max(1, runs // (jobs * 4))))
    ok = [r for r in rows if r is not None]
    err = [r[0] for r in ok]
    return CoverageReport(
        _mean(err),
        float(np.sqrt(np.mean(np.square(err)))) if err else None,
        _mean([r[1] for r in ok]),
        _mean([r[3] for r in ok if r[2]]),
        _mean([r[3] for r in ok if not r[2]]),
        _mean([r[4] for r in ok]),
        runs - len(ok),
        _mean([r[5] for r in ok if r[5] is not None]),
        runs,
    )
