"""Registry-driven eligibility and bounded historical screening."""

from collections.abc import Mapping
from inspect import signature
from typing import Any

import numpy as np
import pandas as pd

from ..core import registry
from ..core._panel import PanelArrays, random_waves
from ..core._split import market_rows
from ..core._tables import Table
from ..core.checks import Check
from ..core.contracts import CrossSection, Panel, Series, Trial
from ..core.errors import DataProblem, NotIdentified
from ..core.i18n import tr
from ..stats import logit
from ._delay import delay_checks
from ._eligibility import _rule, cross_rule
from ._graph import screen_graph
from ._planning import PlanReport, _Context
from ._trial import trial_checks, trial_exclusion

__all__ = ["PlanReport", "_Context", "build"]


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
    if donors:
        if k >= 2 and donors >= 2 and c.pre:
            _did_support(a, c, end)
        history = a.Y[:, : c.pre]
        if c.pre >= 2 and np.all(history == history.flat[0]):
            c.flags.add("constant")
        if not np.isfinite(a.Y).all() or not np.isfinite(a.D).all():
            c.flags.add("incomplete")
        if not np.all(a.weights == a.weights.flat[0]):
            c.flags.add("weights")
        if not (exposed & ~a.launch).any(axis=1)[exposed.any(axis=1)].all():
            c.flags.add("none")
            return
    _size_flags(data, c, donors, int((a.D[:, c.pre] == 0).sum()))
    if donors and donors < 19:
        c.checks.append(Check("study.donors", "warn", statistic=donors))
    if c.pre == 1:
        c.checks.append(Check("study.trend", "skip"))
        if c.post > 1 and donors:
            c.checks.append(Check("study.first", "warn"))
    if not donors and c.pre and "correction" not in c.flags:
        _aggregate_series(data, a, c, dates)


def _did_support(a: PanelArrays, c: _Context, end: int) -> None:
    if not np.isfinite(a.Y[:, :end]).all() or not np.isfinite(a.D[:, :end]).all():
        c.flags.add("pairs")
        return
    exposed = a.D[:, :end] == 1
    treated_units = exposed.any(axis=1)
    if c.pre == 1 and treated_units.sum() < 2:
        c.flags.add("window_single")
        return
    if any(len(pd.unique(a.clusters[arm])) < 2 for arm in (treated_units, ~treated_units)):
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
            use = treated | (onset > j)
            x = np.column_stack((np.ones(use.sum()), a.covariates[use, base]))
            for t in (j, base):
                w = a.weights[use, t]
                if t == base and np.array_equal(w, a.weights[use, j]):
                    continue
                prob = logit.fit(treated[use], x, weights=w).predict(x)
                if np.any((prob <= 0) | (prob >= 1)):
                    c.flags.add("overlap")
                    return


def _size_flags(data: Panel, c: _Context, donors: int, available: int) -> None:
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
            "limited": donors < 19,
            "pool": donors <= k,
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


def _exclude(spec: registry.MethodSpec, c: _Context, assignment: str) -> tuple[str | None, int]:
    if "correction" in c.flags and spec.id != "did.att_gt":
        return "correction", 100
    if spec.id == "geo.lift" and "geo_budget" in c.flags:
        # Random assignment and a common launch date describe different design axes.
        assignment = "single_event"
        key, rank = _rule(spec.id, c.flags - {"budget"})
    elif spec.id == "switchback.effect":
        if "reversal" not in c.flags:
            return "design", 100
        # Neither an untreated donor nor a shared baseline is required.
        key, rank = _rule(spec.id, c.flags - {"reversal", "alone", "baseline"})
    else:
        key, rank = _rule(spec.id, c.flags)
    if spec.id == "obs.aipw":
        rank = 0
    if spec.id == "geo.tbr" and not key and isinstance(c.data, Panel):
        a = c.data.arrays()
        controls = ~(a.D == 1).any(axis=1)
        if (
            c.pre < 3
            or c.data.weight
            or c.data.denominator
            or "incomplete" in c.flags
            or not controls.any()
            or not (a.D[~controls, c.pre :] == 1).all()
            or np.ptp(a.Y[controls, : c.pre].sum(axis=0)) == 0
        ):
            return "tbr", rank
    if spec.id == "geo.lift" and not key:
        # The default geo lift delegates to SDID with the same donor requirements.
        key, _ = _rule("synth.sdid", c.flags - {"budget"})
    if key:
        return key, rank
    if not isinstance(c.data, spec.needs):
        return "input", rank
    design = "single_event" if "alone" in c.flags and assignment == "staged" else assignment
    if design not in spec.designs:
        return "design", rank
    if isinstance(c.data, CrossSection) and spec.id.startswith(("rdd.", "iv.")):
        reason, rank = cross_rule(c.data, spec.id)
        if reason or spec.tier != "experimental":
            return reason, rank
    if spec.tier == "experimental":
        return "tier", rank
    if isinstance(c.data, Trial) and (reason := trial_exclusion(c.data, spec.id)):
        return reason, rank
    options = _options(spec.id, c)
    if (
        "limited" in c.flags
        and spec.inference in {"placebo", "refit_placebo"}
        and "inference" not in options
    ):
        return "donors", rank
    try:
        signature(registry._functions[spec.id]).bind(c.data, **options)
    except TypeError:
        return "params", rank
    return None, rank


def _options(name: str, c: _Context) -> dict[str, Any]:
    if name == "experiment.budget_split" and isinstance(c.data, Trial):
        return {
            "metric": next(
                (m.name for m in c.data.metrics if getattr(m, "column", None) == "split"), "split"
            )
        }
    if name == "experiment.cannibalization":
        return {}
    if name.startswith("experiment.") and isinstance(c.data, Trial) and len(c.data.metrics) == 1:
        return {"metric": c.data.metrics[0].name}
    if name == "synth.sc" and "limited" in c.flags:
        return {"inference": "conformal"}
    if name == "synth.sdid" and c.flags.intersection({"limited", "pool"}):
        return {"inference": "bootstrap"}
    return {}


def _input(name: str, c: _Context, original: Table) -> Table:
    data = c.data if isinstance(c.data, registry.lookup(name).needs) else original
    if name == "did.two_by_two" and isinstance(data, Panel) and c.pre == 1:
        return data.window(data.data[data.time].min(), c.start)
    return data


def _estimation_input(
    name: str, c: _Context, original: Table, plan: PlanReport, lang: str
) -> tuple[Table, pd.Series]:
    spec = registry.lookup(name)
    if spec.kind != "estimator":
        raise DataProblem(tr("registry.replay", lang, id=name))
    row = plan.table.set_index("method").loc[name]
    data = _input(name, c, original)
    if not isinstance(data, spec.needs):
        raise DataProblem(tr("study.input", lang))
    if row.reason_key == "graph":
        raise DataProblem(row.reason)
    blocked = {"cutoff", "instrument", "input", "design"}
    if name.startswith(("rdd.", "iv.")) and row.reason_key in blocked:
        raise DataProblem(row.reason)
    return data, row


def _screen(
    name: str, c: _Context, params: Mapping[str, Any]
) -> tuple[float | None, float | None, int]:
    if (
        name in {"did.staggered_random", "switchback.effect"}
        or not isinstance(c.data, Panel)
        or c.pre < 3
    ):
        return None, None, 0
    registry.lookup("design.backtest")
    synthetic = name.startswith("synth.")
    minimum = 5 if synthetic else 3 if name == "geo.tbr" else 2
    if c.pre <= minimum:
        return None, None, 0
    # Nested cross-validation refits every donor. Bound these pilots to
    # one null window, keeping the estimator and donor pool unchanged.
    nested = name in {"synth.matrix_completion", "synth.penalized"}
    runs = 3 if synthetic and name not in {"synth.sc", "synth.sdid"} else 10
    if name == "synth.sdid" and c.treated > 1:
        runs = 3
    try:
        result = registry._functions["design.backtest"](
            c.data,
            name,
            1 if nested else min(c.post, c.pre - minimum),
            step=c.pre if nested else 1,
            n_treated=c.treated,
            min_pre=minimum,
            max_runs=1 if nested else runs,
            params=params,
            effects=(0,) if nested else (0, 0.05),
        )
    except NotIdentified:
        return None, None, 0
    return result.size, result.mde, int((result.runs.effect == 0).sum())


def _history(
    name: str, c: _Context, params: Mapping[str, Any], lang: str, key: str | None = None
) -> dict[str, Any]:
    status = "excluded"
    size = mde = None
    runs = 0
    if key is None:
        size, mde, runs = _screen(name, c, params)
        status = "eligible"
        if size is None:
            key = "unavailable"
            if runs:
                status = "possible"
        elif size > 0.10:
            status, key = "possible", "size"
        else:
            key = "screen"
    return {
        "status": status,
        "reason": tr("study." + key, lang),
        "reason_key": key,
        "size": size,
        "mde": mde,
        "runs": runs,
    }


def _recommend(table: pd.DataFrame) -> str | None:
    ok = table[(table.status == "eligible") & ~(table["size"] > 0.10)]
    return str(ok.method.iloc[0]) if len(ok) else None


def build(
    data: Table, assignment: str, budget: bool, lang: str, graph: Any = None
) -> tuple[PlanReport, _Context]:
    """Evaluate the decision table without fitting on post-launch outcomes."""
    budget = budget or (isinstance(data, Trial) and market_rows(data))
    c = _context(data, budget, assignment)
    if budget and isinstance(data, Panel):
        c.checks.append(Check("study.geo_budget", "fail", critical=True))
    rows = []
    for spec in registry.methods().query("kind == 'estimator'").id.map(registry.lookup):
        key, rank = _exclude(spec, c, assignment)
        history = _history(spec.id, c, _options(spec.id, c), lang, key)
        rows.append({"method": spec.id, "tier": spec.tier, "rank": rank, **history})
    ranked = pd.DataFrame(rows).sort_values(["rank", "method"], ignore_index=True)
    t = ranked.drop(columns="rank")
    sets, reason = screen_graph(data, graph, t, c.checks, lang)
    recommended = _recommend(t)
    missing = () if recommended else tuple(dict.fromkeys(t.reason))
    if isinstance(data, Trial) and not recommended:
        c.checks.extend(trial_checks(data, set(t.reason_key)))
    if budget and not recommended:
        missing = tuple(dict.fromkeys((tr("study.budget", lang), *missing)))
        if isinstance(data, Trial) and assignment == "random":
            recommended = "experiment.budget_split"

    if reason:
        missing = tuple(dict.fromkeys((reason, *missing)))
    return PlanReport(t, recommended, tuple(c.checks), missing, c.start, c.source, sets), c
