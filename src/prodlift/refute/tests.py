"""Negative controls and sensitivity checks for registered estimators."""

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from ..core.checks import Check, Status
from ..core.contracts import CrossSection, Panel, Series, Trial
from ..core.effect import Effect
from ..core.errors import DataProblem, ProdliftError
from ..core.i18n import tr
from ..core.registry import _unsaved_models, method, rerun

Data = Panel | Series | CrossSection | Trial
_SIGN = ("placebo_units", "leave_one_out", "window")
_TIME = ("placebo_time", "window", "inject")
_ALL = (
    "switchback.carryover",
    *_TIME,
    "placebo_units",
    "leave_one_out",
    "placebo_outcome",
    "noise_covariate",
)


@dataclass(frozen=True)
class RefutationReport:
    """Ordered diagnostics suitable for Effect.with_checks(*report.checks)."""

    checks: tuple[Check, ...]
    meta: dict[str, str] = field(default_factory=dict)


class _Skip(Exception):
    pass


def _column(df: pd.DataFrame) -> str:
    key = "_refute"
    while key in df:
        key += "_"
    return key


def _replay_frame(p: Data, frame: pd.DataFrame, **changes: Any) -> Data:
    """Keep the calibration of a derived sample, including omitted periods."""
    if isinstance(p, Panel) and p.maturity is None:
        changes["_history"] = None
    return replace(p, data=frame, **changes)


def _history(p: Panel | Series) -> tuple[Panel | Series, pd.Series]:
    if isinstance(p, Series):
        df = p.data.loc[p.data[p.time] < p.start]
    else:
        pre = p.history()
        df = pre.data
    times = df[p.time].drop_duplicates().sort_values()
    if len(times) < 2:
        raise _Skip("short")
    start = times.iloc[len(times) // 2]
    mask = df[p.time] >= start
    if isinstance(p, Series):
        return replace(p, data=df, start=start), mask
    a = p.arrays()
    treated = a.units[(a.D == 1).any(axis=1)]
    mask = mask & df[p.unit].isin(treated)
    key = _column(df)
    placebo = _replay_frame(pre, df.assign(**{key: mask.astype(int)}), cohort=None, treated=key)
    assert isinstance(placebo, Panel)
    return placebo, mask


def _placebo_units(e: Effect, p: Data) -> Check:
    if not isinstance(p, Panel):
        raise _Skip("unsupported")
    a = p.arrays()
    donors = a.units[~(a.D == 1).any(axis=1)]
    active = np.flatnonzero((a.D == 1).any(axis=1))
    if len(donors) < 2 or not active.size:
        raise _Skip("donors")
    df = p.data.loc[p.data[p.unit].isin(donors)]
    start = a.periods[np.flatnonzero((a.D == 1).any(axis=0))[0]]
    key = _column(df)
    count = 1
    for donor in donors:
        mask = (df[p.unit] == donor) & (df[p.time] >= start)
        placebo = _replay_frame(p, df.assign(**{key: mask.astype(int)}), cohort=None, treated=key)
        value = rerun(e, placebo).absolute.value
        if not np.isfinite(value):
            raise _Skip("fit")
        count += int(abs(value) >= abs(e.absolute.value))
    value, floor, limit = count / (1 + len(donors)), 1 / (1 + len(donors)), 0.1
    # With fewer than nine donors even the largest effect cannot pass.
    weak = value == floor > limit
    status: Status = "warn" if weak else "fail" if value > limit else "pass"
    return Check("placebo_units", status, False, value, limit, {"min_p": floor, "weak": weak})


def _variants(name: str, e: Effect, p: Data) -> Iterator[Data]:
    df = p.rows(name) if isinstance(p, Trial) else p.data
    if name == "window" and isinstance(p, (Panel, Series)):
        t = df[p.time]
        for edge in (t.min(), t.max()):
            if isinstance(p, Panel):
                times = t[t != edge]
                yield p.window(times.min(), times.max())
            else:
                yield replace(p, data=df.loc[t != edge])
    elif name == "leave_one_out":
        if isinstance(p, Panel):
            a = p.arrays()
            exposed = (a.D == 1).any(axis=1)
            if e.method.startswith("synth."):
                groups = df[p.unit].where(df[p.unit].isin(a.units[~exposed]))
            elif p.cluster:
                groups = df[p.cluster]
            elif np.unique(np.argmax(a.D[exposed] == 1, axis=1)).size > 1:
                starts = dict(
                    zip(a.units[exposed], np.argmax(a.D[exposed] == 1, axis=1), strict=True)
                )
                groups = df[p.unit].map(starts)
            else:
                groups = df[p.unit]
        elif isinstance(p, Series):
            for key in p.controls:
                yield replace(p, controls=tuple(x for x in p.controls if x != key))
            return
        elif p.cluster:
            groups = df[p.cluster]
        else:
            return
        for group in groups.dropna().unique():
            yield _replay_frame(p, df.loc[groups != group])


def _sign(name: str, e: Effect, p: Data) -> float:
    worst = None
    invalid = False
    for variant in _variants(name, e, p):
        try:
            value = rerun(e, variant).absolute.value
        except ProdliftError:
            invalid = True
            continue
        if not np.isfinite(value):
            invalid = True
            continue
        if value * e.absolute.value < 0:
            return value
        if worst is None or abs(value) < abs(worst):
            worst = value
    if invalid:
        raise _Skip("fit")
    if worst is None:
        raise _Skip("unsupported")
    return worst


def _noise(e: Effect, p: Data) -> float:
    if isinstance(p, Trial) or e.se is None or not np.isfinite(e.se):
        raise _Skip("unsupported")
    if e.method.startswith("did.") and e.method not in (
        "did.att_gt",
        "did.two_by_two",
        "did.triple",
    ):
        raise _Skip("unsupported")
    if e.method == "series.its" or e.method.startswith("synth."):
        raise _Skip("unsupported")
    key = _column(p.data)
    rng = np.random.default_rng(e.meta.get("seed", 0))
    df = p.data.assign(**{key: rng.normal(size=len(p.data))})
    data: Data
    if isinstance(p, Series):
        data = replace(p, data=df, controls=(*p.controls, key))
    else:
        data = _replay_frame(p, df, covariates=(*p.covariates, key))
    return abs(rerun(e, data).absolute.value - e.absolute.value)


def _scenario(name: str, p: Data, outcome: str | None) -> tuple[Data, float]:
    if isinstance(p, Trial):
        raise _Skip("unsupported")
    if name == "placebo_outcome":
        if not outcome or outcome == p.outcome or outcome not in p.data:
            raise _Skip("outcome")
        if isinstance(p, Series) and outcome in p.controls:
            p = replace(p, controls=tuple(x for x in p.controls if x != outcome))
        elif isinstance(p, (Panel, CrossSection)) and outcome in p.covariates:
            p = replace(p, covariates=tuple(x for x in p.covariates if x != outcome))
        return replace(p, outcome=outcome), 0.0
    if not isinstance(p, (Panel, Series)):
        raise _Skip("unsupported")
    pre, mask = _history(p)
    if name == "placebo_time":
        return pre, 0.0
    df = pre.data.copy()
    denom = df[pre.denominator] if pre.denominator else 1.0
    delta = float(abs((df[p.outcome] / denom).mean()) * 0.05) or 1.0
    df[p.outcome] = df[p.outcome] + delta * mask * denom
    return _replay_frame(pre, df), delta


def _its_margin(data: Series, level: float) -> float:
    """Student margin for the post mean minus the extrapolated pre trend."""
    y = data.data[data.outcome].to_numpy(dtype=float)
    n = int((data.data[data.time] < data.start).sum())
    h = len(y) - n
    df = len(y) - 4
    rss = 0.0
    for segment in (y[:n], y[n:]):
        time = np.arange(len(segment)) - (len(segment) - 1) / 2
        centered = segment - segment[0]
        residual = centered - centered.mean() - time * ((time @ centered) / (time @ time))
        rss += float(residual @ residual)
    # The pre and post midpoints are len(y)/2 periods apart.
    leverage = 1 / h + 1 / n + 3 * len(y) ** 2 / (n * (n**2 - 1))
    return float(student_t.isf((1 - level) / 2, df) * np.sqrt(leverage * rss / df))


def _at_level(e: Effect, data: Data, level: float) -> Effect:
    """Replay at another confidence level, wherever the method keeps it."""
    if level == e.level:
        return rerun(e, data)
    if e.method == "geo.lift":
        options = {**(e.meta["params"]["params"] or {}), "level": level}
        return rerun(e, data, params=options)
    key = "confidence" if e.method == "series.structural" else "level"
    return rerun(e, data, **{key: level})


def _interval(name: str, e: Effect, p: Data, outcome: str | None, count: int) -> Check:
    data, target = _scenario(name, p, outcome)
    level = 0.95 if name == "inject" else e.level
    result = _at_level(e, data, level)
    value, lo, hi = result.absolute
    if result.level != level or not np.isfinite(value):
        raise _Skip("fit")
    if not lo <= hi:
        raise _Skip("interval")
    fail = not lo <= target <= hi
    critical = True
    params = {"low": lo, "high": hi, "level": level}
    # Keep nominal flags visible, but control family-wise false downgrades.
    its = e.method == "series.its"
    if fail and (count > 1 or its):
        adjusted = 1 - (1 - level) / count
        confirmation = _at_level(e, data, adjusted)
        _, lower, upper = confirmation.absolute
        if its and isinstance(data, Series):
            margin = _its_margin(data, adjusted)
            lower, upper = min(lower, value - margin), max(upper, value + margin)
        critical = confirmation.level == adjusted and (lower > target or upper < target)
        params.update(adjusted_level=adjusted, adjusted_low=lower, adjusted_high=upper)
    return Check(name, "fail" if fail else "pass", critical, value, target, params)


def _check(name: str, e: Effect, p: Data, outcome: str | None, count: int) -> Check:
    if name == "switchback.carryover":
        if e.method != "switchback.effect" or not isinstance(p, Panel):
            raise _Skip("unsupported")
        longer = rerun(e, p, carryover=e.meta["params"]["carryover"] + 2)
        delta = longer.absolute.value - e.absolute.value
        # Require disjoint intervals before a critical downgrade.
        left, right = (e.absolute, longer.absolute) if delta >= 0 else (longer.absolute, e.absolute)
        limit = (left.high - left.value) + (right.value - right.low)
        return Check(name, "fail" if abs(delta) > limit else "warn", True, delta, limit)
    if name in _SIGN and e.absolute.low <= 0 <= e.absolute.high:
        raise _Skip("null")
    if name == "placebo_units":
        return _placebo_units(e, p)
    if name in _SIGN:
        value, limit = _sign(name, e, p), 0.0
        fail = value * e.absolute.value < 0
    elif name == "noise_covariate":
        value = _noise(e, p)
        assert e.se is not None
        limit = 0.5 * e.se
        fail = value > limit
    else:
        return _interval(name, e, p, outcome, count)
    if not np.isfinite(value):
        raise _Skip("fit")
    return Check(
        name,
        "fail" if fail else "pass",
        name != "noise_covariate",
        value,
        limit,
    )


def _defaults(e: Effect) -> tuple[str, ...]:
    family = e.method.partition(".")[0]
    if family == "switchback":
        return ("switchback.carryover",)
    if e.method == "bridge.causalpy.synthetic_control":
        return _TIME
    if family == "synth":
        return (*_TIME, "leave_one_out", "placebo_units", "placebo_outcome")
    if family == "did":
        return (*_TIME, "leave_one_out", "placebo_outcome", "noise_covariate")
    if family == "series":
        return (*_TIME, "placebo_outcome")
    return ("leave_one_out", "placebo_outcome", "noise_covariate")


@method(
    id="refute.run",
    needs=Effect,
    kind="diagnostic",
    references=("doi:10.1198/jasa.2009.ap08746", "doi:10.1097/EDE.0b013e3181d61eeb"),
    assumptions=("stable_pre_trends", "exchangeable_donors"),
    tier="validated",
    coverage=("test_refute.py::test_false_alarm",),
)
def run(
    effect: Effect,
    data: Data,
    tests: Iterable[str] | None = None,
    *,
    placebo_outcome: str | None = None,
    models: Mapping[str, Any] | None = None,
) -> RefutationReport:
    """Replay falsification tests under stable pre-trends and exchangeable donors.

    Specify the negative control column explicitly. Effects store client models
    by class name, so pass them again in models. Time tests split pre-history
    in half. Inject adds 5% of the absolute historical mean (one at zero).
    Unit ranks use (1 + number at least as extreme) / (1 + donor count)
    and only warn when the top rank among too few donors exceeds 0.1.
    Unit ranks and noise sensitivity are advisory. Interval failures are
    critical only when confirmed at Bonferroni-adjusted confidence.
    Short segments can underestimate HAC uncertainty. ITS also requires
    exclusion by the Student interval under independent Gaussian errors
    with equal variance across both segments.

    Examples
    --------
    >>> from prodlift import sim, series
    >>> s = sim.series(seed=12).data
    >>> run(series.its(s), s, ["placebo_time"]).checks[0].id
    'placebo_time'
    """
    e = effect
    params = {**e.meta.get("params", {}), **(models or {})}
    if models:
        e = replace(e, meta={**e.meta, "params": params})
    missing = ", ".join(_unsaved_models(e.method, params))
    names = _defaults(e) if tests is None else (tests,) if isinstance(tests, str) else tests
    names = tuple(names)
    intervals = {"placebo_time", "inject"} if isinstance(data, (Panel, Series)) else set()
    if placebo_outcome:
        intervals.add("placebo_outcome")
    count = len(intervals.intersection(names))
    checks = []
    for name in names:
        if name not in _ALL:
            raise DataProblem(tr("refute.unknown", name=name))
        try:
            if not isinstance(data, (Panel, Series, CrossSection, Trial)):
                raise _Skip("unsupported")
            if missing:
                raise _Skip("models")
            checks.append(_check(name, e, data, placebo_outcome, count))
        except (_Skip, ProdliftError) as exc:
            reason = str(exc) if isinstance(exc, _Skip) else "fit"
            details = {"reason": reason, "names": missing} if missing else {"reason": reason}
            checks.append(Check(name, "skip", params=details))
    return RefutationReport(tuple(checks))
