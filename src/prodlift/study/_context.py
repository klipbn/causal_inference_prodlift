"""Facts about the input that decide which methods can answer."""

from math import factorial, perm, prod
from typing import Any

import numpy as np
import pandas as pd

from ..core._panel import PanelArrays, random_waves
from ..core._tables import Table
from ..core.checks import Check
from ..core.contracts import Panel, Series
from ..stats import logit
from ._delay import delay_checks
from ._planning import _Context

# The smallest p-value is 1 / (placebos + 1), and 19 placebos only reach 0.05 itself.
_RANKS = 20


def _context(data: Table, budget: bool, assignment: str = "") -> _Context:
    c = _Context(data, {"budget"} if budget else set(), [])
    if isinstance(data, Panel):
        _panel_context(data, c, assignment)
    if isinstance(c.data, Series):
        _series_context(c.data, c)
    return c


def _aggregate_series(data: Panel, a: PanelArrays, c: _Context, dates: list[Any]) -> None:
    # A cross-unit mean has no independent control series.
    # Contract weights include the denominator for ratio outcomes.
    valid = np.isfinite(a.Y) & np.isfinite(a.weights)
    weights = np.where(valid, a.weights, 0.0)
    mean = np.sum(np.where(valid, a.Y, 0.0) * weights, axis=0) / weights.sum(axis=0)
    frame = pd.DataFrame({data.time: dates, data.outcome: mean})
    # Preserve the actual launch date in the protocol, but fit only
    # complete periods, including for staggered partial launches.
    frame = frame.loc[~a.launch.any(axis=0)]
    post = frame.loc[frame[data.time] >= c.start, data.time]
    if post.empty:
        c.flags.add("none")
        return
    c.data = Series(frame, data.time, data.outcome, post.iloc[0])


def _panel_context(data: Panel, c: _Context, assignment: str) -> None:
    a = data.arrays()
    delay_checks(data, a, c.checks)
    if data._adjustment is not None:
        c.flags.add("correction")
    exposed = a.D == 1
    c.treated = k = int(exposed.any(axis=1).sum())
    donors = len(a.units) - k
    c.flags.add("panel")
    if not data.related:
        c.checks.append(Check("study.related", "warn"))
    c.start, c.source = data._launch_label, data.cohort or data.treated
    if not k:
        c.flags.add("none")
        return
    dates = data.data[data.time].drop_duplicates().sort_values().tolist()
    c.pre = int(exposed.any(axis=0).argmax())
    c.post = len(dates) - c.pre - int(a.launch[:, c.pre].any())
    if not (exposed & ~a.launch).any():
        c.flags.add("none")
        return
    if (np.maximum.accumulate(exposed, axis=1) & (a.D == 0)).any():
        c.flags.add("reversal")
    # Check degeneracy only, without comparing outcomes between arms.
    end = 2 if c.pre == 1 and donors else len(a.periods)
    analysis = a.Y[:, :end]
    measured = analysis[np.isfinite(analysis) & ~a.launch[:, :end]]
    if not measured.size or np.all(measured == measured[0]):
        c.flags.add("flat")
        c.checks.append(Check("study.flat", "warn"))
    if "budget" in c.flags and donors and exposed[exposed.any(axis=1), c.pre].all():
        c.flags.add("geo_budget")
    if assignment == "random" and random_waves(a):
        return
    c.flags.add("no_waves")
    missing = np.any(~(np.isfinite(a.Y) & np.isfinite(a.D)), axis=1)
    if missing.any():
        c.flags.add("incomplete")
        if missing[exposed.any(axis=1)].any():
            c.flags.add("treated_gaps")
    if donors:
        if k >= 2 and donors >= 2 and c.pre:
            _did_support(a, c, end)
        history = a.Y[:, : c.pre]
        if c.pre >= 2 and np.all(history == history.flat[0]):
            c.flags.add("constant")
        if not np.all(a.weights == a.weights.flat[0]):
            c.flags.add("weights")
        if not (exposed & ~a.launch).any(axis=1)[exposed.any(axis=1)].all():
            c.flags.add("none")
            return
    starts = exposed[exposed.any(axis=1)].argmax(axis=1)
    waves = np.unique(starts, return_counts=True)[1].tolist()
    _size_flags(data, c, donors, int((a.D[:, c.pre] == 0).sum()), waves)
    if donors and donors < _RANKS and c.flags & {"pool", "coarse"}:
        c.checks.append(Check("study.donors", "warn", statistic=donors))
    if c.pre == 1:
        c.checks.append(Check("study.trend", "skip"))
        if c.post > 1 and donors:
            c.checks.append(Check("study.first", "warn"))
    if not donors and c.pre and "correction" not in c.flags:
        _aggregate_series(data, a, c, dates)


def _did_support(a: PanelArrays, c: _Context, end: int) -> None:
    seen = np.isfinite(a.Y[:, :end]) & np.isfinite(a.D[:, :end])
    complete = seen.all(axis=1)
    exposed = a.D[:, :end] == 1
    treated_units = exposed.any(axis=1)
    arms = (treated_units, ~treated_units)
    if not complete.all():
        # Most DiD estimators use the observed pairs of a unit with gaps.
        c.flags.add("gaps")
        if any(len(pd.unique(a.clusters[arm & complete])) < 2 for arm in arms):
            c.flags.add("pairs")
            return
    if c.pre == 1 and treated_units.sum() < 2:
        c.flags.add("window_single")
        return
    if any(len(pd.unique(a.clusters[arm])) < 2 for arm in arms):
        c.flags.add("clusters")
        return
    if "reversal" in c.flags:
        return
    # LP may draw each horizon from a different cohort, stacked needs one intact window.
    starts = exposed[treated_units].argmax(axis=1)
    if starts.max() < 3 or starts.min() + 3 >= end:
        c.flags.add("lp_window")
    if not np.any((starts >= 3) & (starts + 3 < end)):
        c.flags.add("stack_window")
    if not a.covariates.shape[2]:
        return
    # Mirror the default not-yet-treated risk sets and varying bases.
    # Only assignment, baseline covariates and exposure weights enter the fit.
    onset = np.where(exposed.any(axis=1), exposed.argmax(axis=1), end)
    for start in np.unique(onset[onset < end]):
        treated = onset == start
        for j in range(1, end):
            base = min(j, start) - 1
            use = (treated | (onset > j)) & seen[:, j] & seen[:, base]
            x = np.column_stack((np.ones(use.sum()), a.covariates[use, base]))
            for t in (j, base):
                w = a.weights[use, t]
                if t == base and np.array_equal(w, a.weights[use, j]):
                    continue
                prob = logit.fit(treated[use], x, weights=w).predict(x)
                if np.any((prob <= 0) | (prob >= 1)):
                    c.flags.add("overlap")
                    return


def _coarse(donors: int, waves: list[int]) -> bool:
    """Report whether joint placebos of all launch dates cannot reach p = 0.05."""
    if donors >= _RANKS or donors <= sum(waves):
        return False
    return perm(donors, sum(waves)) // prod(map(factorial, waves)) < _RANKS


def _size_flags(data: Panel, c: _Context, donors: int, available: int, waves: list[int]) -> None:
    k = c.treated
    c.flags.update(
        key
        for key, test in {
            "single": k == 1,
            "many": k > 1,
            "small": 2 <= k <= 9,
            "large": k >= 10 and available >= 10,
            "few": donors < 2,
            "alone": not donors,
            "short": c.pre < 5,
            "baseline": c.pre < 2,
            "multi": c.pre != 1 or data.cohort_meaning == "includes_launch",
            "limited": donors < _RANKS,
            "pool": donors <= k,
            "coarse": _coarse(donors, waves),
            "lone": 1 in waves,
        }.items()
        if test
    )


def _series_context(s: Series, c: _Context) -> None:
    if c.source is None:
        c.source, c.start = "start", s.start
    c.pre = int((s.data[s.time] < s.start).sum())
    c.post = len(s.data) - c.pre
    c.flags.add("controls" if s.controls else "series")
    if "flat" not in c.flags and s.data[s.outcome].nunique() == 1:
        c.flags.add("flat")
        c.checks.append(Check("study.flat", "warn"))
    if not c.post:
        c.flags.add("none")
    if c.post < 2 or len(s.data) <= 4:
        c.flags.add("weak_its")
    if c.pre < 2:
        c.flags.add("weak_series")
        return
    # The default local level needs one innovation beyond the seasonal
    # state dimension and the predictors retained on the pre-period.
    x = s.data.iloc[: c.pre][list(s.controls)].to_numpy(float)
    varying = np.ptp(x, axis=0) > 8 * np.finfo(float).eps * np.abs(x[0])
    if c.pre <= (s.season or 1) + varying.sum():
        c.flags.add("state_history")
