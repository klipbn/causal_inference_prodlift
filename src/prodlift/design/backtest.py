"""Replay selection and estimation on untreated history."""

from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, replace
from inspect import signature
from itertools import combinations, product
from math import comb
from multiprocessing import get_context
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from ..core import registry
from ..core._panel import PanelArrays
from ..core.contracts import Panel
from ..core.effect import Effect
from ..core.errors import DataProblem, NotIdentified, invalid_field
from ..core.i18n import tr
from ..core.registry import method as register

Units = tuple[int, ...]
Selector = Callable[[NDArray[np.float64], Units], Sequence[int]]
Job = tuple[int, Units, int]


@dataclass(frozen=True)
class Backtest:
    """Null bias and coverage, rejection rates and individual historical fits.

    Rates are None if any p-value is missing or cannot fall below .05.
    MDE is the smallest positive tested lift reaching 80% power, if known.
    """

    size: float | None
    power: dict[float, float | None]
    mde: float | None
    bias: float
    coverage: float | None
    runs: pd.DataFrame

    def p_value(self, effect: Effect | float) -> float:
        """Two-sided plus-one rank among null estimates, including ties."""
        value = effect.absolute.value if isinstance(effect, Effect) else effect
        if not np.isfinite(value):
            raise invalid_field("effect")
        scores = self.runs.loc[self.runs.effect == 0, "estimate"].abs()
        return (1 + int((scores >= abs(value)).sum())) / (1 + len(scores))


def _summarize(runs: pd.DataFrame) -> Backtest:
    power: dict[float, float | None] = {}
    for x, g in runs.groupby("effect"):
        valid = g.p_value.between(0, 1).all() and not (g.min_p_value >= 0.05).any()
        power[float(x)] = float((g.p_value < 0.05).mean()) if valid else None
    null = runs[runs.effect == 0]
    coverage = None
    if not null[["low", "high"]].isna().any().any():
        coverage = float(((null.low <= 0) & (null.high >= 0)).mean())
    mde = None
    if power[0] is not None:
        for x, v in sorted(power.items()):
            if x > 0:
                if v is None:
                    break
                if v >= 0.8:
                    mde = x
                    break
    return Backtest(power[0], power, mde, float(null.estimate.mean()), coverage, runs)


def _schedule(n: int, k: int, starts: range, limit: int, seed: int) -> list[Job]:
    rng = np.random.default_rng(seed)
    if len(starts) * comb(n, k) <= limit:
        pairs = list(product(starts, combinations(range(n), k)))
    else:
        # Draw unique assignments without materializing a combinatorial grid.
        seen: dict[tuple[int, Units], None] = {}
        while len(seen) < limit:
            pre = starts[int(rng.integers(len(starts)))]
            ids = tuple(sorted(rng.choice(n, k, replace=False).tolist()))
            seen[pre, ids] = None
        pairs = list(seen)
    return [(p, u, int(rng.integers(2**32))) for p, u in pairs]


@dataclass(frozen=True)
class _Procedure:
    history: Panel
    a: PanelArrays
    horizon: int
    grid: tuple[float, ...]
    method: str
    params: dict[str, Any]
    select: Selector | None
    seeded: bool

    def _rows(self, pre: int, units: Units) -> list[int]:
        n = len(self.a.units)
        if self.select is None:
            return [*units, *(i for i in range(n) if i not in units)]
        donors = list(self.select(self.a.Y[:, :pre].copy(), units))
        if (
            not donors
            or any(
                not isinstance(i, (int, np.integer))
                or isinstance(i, (bool, np.bool_))
                or i < 0
                or i >= n
                for i in donors
            )
            or len(set(donors).union(units)) != len(donors) + len(units)
        ):
            raise invalid_field("select")
        return [*units, *donors]

    def _sample(self, rows: list[int], k: int, pre: int, x: float) -> Panel | PanelArrays:
        a = self.a
        end = pre + self.horizon
        if registry.lookup(self.method).needs is PanelArrays:
            y = a.Y[rows, :end]
            y[:k, pre:] *= 1 + x
            d = np.zeros_like(y)
            d[:k, pre:] = 1
            cohort = np.full(len(rows), np.inf)
            cohort[:k] = a.periods[pre]
            return PanelArrays(
                y,
                d,
                a.weights[rows, :end],
                a.covariates[rows, :end],
                a.units[rows],
                a.periods[:end].copy(),
                a.clusters[rows],
                cohort,
                np.zeros_like(y, dtype=bool),
            )
        p = self.history
        # The validated history is balanced and sorted by unit and time.
        idx = np.arange(len(p.data)).reshape(a.Y.shape)[rows, :end].ravel()
        f = p.data.iloc[idx].copy()
        d = np.zeros((len(rows), end), dtype=bool)
        d[:k, pre:] = True
        f.loc[d.ravel(), p.outcome] *= 1 + x
        name = p.treated or p.cohort
        assert name is not None
        f[name] = d.ravel().astype(float)
        return replace(p, data=f, treated=name, cohort=None, cohort_meaning="first_full_period")

    def __call__(self, job: Job) -> list[dict[str, Any]]:
        pre, units, seed = job
        registry.lookup(self.method)
        fn = registry._functions[self.method]
        rows = []
        for x in self.grid:
            selected = self._rows(pre, units)
            sample = self._sample(selected, len(units), pre, x)
            params = deepcopy(self.params)
            if self.seeded:
                params["seed"] = seed
            e = fn(sample, **params)
            if not isinstance(e, Effect) or not np.isfinite(e.absolute.value):
                raise DataProblem(tr("registry.replay", id=self.method))
            value, low, high = e.absolute
            target = self.a.Y[list(units), pre : pre + self.horizon]
            rows.append(
                {
                    "start": self.a.periods[pre],
                    "treated": tuple(self.a.units[list(units)]),
                    "effect": x,
                    "truth": float(x * target.mean()),
                    "estimate": value,
                    "low": low,
                    "high": high,
                    "p_value": e.p_value,
                    "min_p_value": e.meta.get("min_p_value") or 0.0,
                    "seed": params.get("seed", seed),
                }
            )
        return rows


def _run(proc: _Procedure, tasks: list[Job], jobs: int) -> Backtest:
    if jobs == 1:
        blocks = list(map(proc, tasks))
    else:
        with ProcessPoolExecutor(min(jobs, len(tasks)), mp_context=get_context("spawn")) as pool:
            blocks = list(pool.map(proc, tasks, chunksize=max(1, len(tasks) // (jobs * 4))))
    return _summarize(pd.DataFrame.from_records([row for block in blocks for row in block]))


def _estimator(method: str, params: Mapping[str, Any] | None) -> tuple[dict[str, Any], bool]:
    spec = registry.lookup(method)
    if spec.kind != "estimator" or spec.needs not in (Panel, PanelArrays):
        raise DataProblem(tr("registry.replay", id=method))
    options = dict(params or {})
    sig = signature(registry._functions[method])
    try:
        sig.bind(None, **options)
    except TypeError as exc:
        raise DataProblem(tr("registry.replay", id=method)) from exc
    return options, "seed" in sig.parameters and "seed" not in options


@register(
    id="design.backtest",
    needs=Panel,
    kind="diagnostic",
    tier="validated",
    references=("doi:10.2202/1544-6115.1585",),
    assumptions=("backtest.exchangeable",),
    coverage=("test_backtest.py::test_control_selection", "test_backtest.py::test_sim_panel"),
)
def backtest(
    panel: Panel,
    method: str,
    horizon: int,
    n_treated: int = 1,
    effects: Sequence[float] = (0, 0.02, 0.05, 0.1),
    select: Selector | None = None,
    max_runs: int = 500,
    *,
    params: Mapping[str, Any] | None = None,
    seed: int = 0,
    jobs: int = 1,
    min_pre: int = 2,
    step: int = 1,
) -> Backtest:
    """Replay a registered estimator on balanced, exchangeable untreated history.

    For each assignment multiply treated outcomes by 1 + lift. Use the
    estimator's strict p < .05 test and rank against null absolute scores
    using (1 + exceedances)/(1 + trials) (Phipson and Smyth, 2010).
    Bias and coverage refer to zero lift. A missing test or minimum p >= .05
    makes that rate unavailable. Insufficient history raises NotIdentified.
    Overlapping windows need not be independent statistical observations.

    Parameters
    ----------
    select : callable, optional
        Deterministic function of a unit-by-pre-period outcome matrix and
        treated row positions. Return distinct donor row positions. For
        jobs > 1 use an importable function.
    params : mapping, optional
        Estimator options. Explicit seeds are retained. Otherwise each
        assignment gets an independent seed shared across its lift grid.
    min_pre, step : int
        First eligible prefix length and spacing between launch dates.

    Examples
    --------
    >>> from prodlift import sim
    >>> p = sim.panel(treated=1, staggered=False).data
    >>> len(backtest(p, "synth.sdid", 3, max_runs=2).runs)
    8
    """
    options, seeded = _estimator(method, params)
    if (
        any(
            type(v) is not int or v < 1 for v in (horizon, n_treated, max_runs, jobs, min_pre, step)
        )
        or type(seed) is not int
        or seed < 0
    ):
        raise invalid_field("horizon / n_treated / max_runs / jobs / min_pre / step / seed")
    grid = tuple(dict.fromkeys([0.0, *map(float, effects)]))
    if not np.isfinite(grid).all() or min(grid) < -1:
        raise invalid_field("effects")
    h = panel.history()
    a = h.arrays()
    n, t = a.Y.shape
    starts = range(min_pre, t - horizon + 1, step)
    if not starts or n <= n_treated or not np.isfinite(a.Y).all():
        raise NotIdentified(tr("backtest.support"))
    proc = _Procedure(h, a, horizon, grid, method, options, select, seeded)
    return _run(proc, _schedule(n, n_treated, starts, max_runs, seed), jobs)
