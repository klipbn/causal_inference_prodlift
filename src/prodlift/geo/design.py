"""Select regions on an earlier, disjoint segment of untreated history."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..core import registry
from ..core._replay import Units, _schedule
from ..core.contracts import Panel
from ..core.errors import NotIdentified, invalid_field
from ..core.i18n import _localized, tr
from ..core.registry import method as register


@dataclass(frozen=True)
class GeoDesign:
    """Relative MDE and false positive rate on holdout. Cost in region-periods."""

    test: tuple[Any, ...]
    control: tuple[Any, ...]
    mde: float | None
    size: float | None
    cost: int
    horizon: int

    def summary(self, lang: str | None = None) -> str:
        """Describe the result in the requested language."""
        missing = tr("summary.missing", lang)
        return tr(
            "summary.geo",
            lang,
            test=len(self.test),
            control=len(self.control),
            cost=self.cost,
            mde=missing if self.mde is None else _localized(self.mde, ".2%", lang),
            size=missing if self.size is None else _localized(self.size, ".2%", lang),
        )


def _select(
    p: Panel,
    method: str,
    k: int,
    horizons: tuple[int, ...],
    candidates: int,
    seed: int,
    params: Mapping[str, Any] | None,
) -> tuple[int, Units]:
    a = p.arrays()
    groups = _schedule(len(a.units), k, range(1), candidates, seed)
    scores = []
    for h in horizons:
        for _, ids, _ in groups:
            bt = registry._functions["design.backtest"](
                p,
                method,
                h,
                k,
                effects=(0,),
                fixed_units=ids,
                max_runs=5,
                seed=seed,
                params=params,
                min_pre=max(2, a.Y.shape[1] // 2),
            )
            # Approximate the detectable shift from the null interval and bias.
            # Scale by campaign baseline since backtest injects multiplicative lift.
            baseline = abs(float(a.Y[list(ids)].mean()))
            if baseline and bt.size is not None:
                width = float((bt.runs.high - bt.runs.low).mean())
                score = (width / 2 + abs(bt.bias)) / baseline
                if np.isfinite(score):
                    scores.append((score, h, ids))
    if not scores:
        raise NotIdentified(tr("backtest.support"))
    _, h, chosen = min(scores)
    return h, chosen


@register(
    id="geo.design",
    needs=Panel,
    kind="diagnostic",
    tier="validated",
    references=("arXiv:2105.07060",),
    assumptions=("backtest.exchangeable", "geo.donors"),
    coverage=("test_geo.py::test_geo_design",),
)
def design(
    panel: Panel,
    n_test: int,
    horizon: int | Sequence[int],
    method: str = "synth.sdid",
    candidates: int = 500,
    *,
    seed: int = 0,
    params: Mapping[str, Any] | None = None,
    effects: Sequence[float] = (0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.5),
    max_runs: int = 50,
) -> GeoDesign:
    """Compare region sets across one or several campaign durations.

    Assume stable untreated dynamics and unaffected donors. Rank up to
    candidates sets per duration by relative null half-width plus absolute
    bias on the first half. Replay the winner on the second half alone.
    MDE is the first supplied lift reaching 80% power, or None. Overlapping
    launch windows can yield noisy size estimates.

    Examples
    --------
    >>> from prodlift import sim
    >>> p = sim.panel(n=40, periods=40, start=32, treated=1).data
    >>> design(p, 1, 3, candidates=1, max_runs=1).cost
    3
    """
    registry.lookup("design.backtest")
    horizons = (horizon,) if isinstance(horizon, int) else tuple(horizon)
    history = panel.history()
    times, mid = _split_dates(history, horizons, n_test, candidates, max_runs, seed)
    train = history.window(times[0], times[mid - 1])
    h, ids = _select(train, method, n_test, horizons, candidates, seed, params)
    holdout = history.window(times[mid], times[-1])
    units = train.arrays().units
    if not np.array_equal(units, holdout.arrays().units):
        raise NotIdentified(tr("backtest.support"))
    bt = registry._functions["design.backtest"](
        holdout,
        method,
        h,
        n_test,
        effects=effects,
        fixed_units=ids,
        seed=seed,
        params=params,
        max_runs=max_runs,
        min_pre=max(2, mid // 2),
    )
    return GeoDesign(
        tuple(units[list(ids)].tolist()),
        tuple(u for i, u in enumerate(units.tolist()) if i not in ids),
        bt.mde,
        bt.size,
        h * n_test,
        h,
    )


def _split_dates(
    history: Panel,
    horizons: tuple[int, ...],
    n_test: int,
    candidates: int,
    max_runs: int,
    seed: int,
) -> tuple[list[Any], int]:
    n, t = history.arrays().Y.shape
    if (
        not horizons
        or any(type(x) is not int or x < 1 for x in (*horizons, n_test, candidates, max_runs))
        or n_test >= n
        or type(seed) is not int
        or seed < 0
    ):
        raise invalid_field("horizon / n_test / candidates / max_runs / seed")
    times = history.data[history.time].drop_duplicates().sort_values().tolist()
    mid = t // 2
    if mid - max(2, mid // 2) < max(horizons):
        raise NotIdentified(tr("backtest.support"))
    return times, mid
