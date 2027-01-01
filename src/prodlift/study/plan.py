"""Registry-driven eligibility and bounded historical screening."""

from collections.abc import Mapping
from dataclasses import replace
from inspect import signature
from typing import Any

import numpy as np
import pandas as pd

from ..core import registry
from ..core._split import market_rows
from ..core._tables import Table
from ..core.checks import Check
from ..core.contracts import CrossSection, Panel, Trial
from ..core.errors import DataProblem, NotIdentified, _ZeroFirstStage
from ..core.i18n import tr
from ._context import _context
from ._eligibility import _rule, cross_rule, next_step
from ._graph import screen_graph
from ._planning import PlanReport, _Context
from ._trial import trial_checks, trial_exclusion

__all__ = ["PlanReport", "_Context", "build"]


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
    if spec.id in ("mediation.natural", "uplift.learner"):
        # They explain who responds and through what, not whether the change worked.
        return "several", rank
    if isinstance(c.data, CrossSection) and spec.id.startswith(("obs.", "rdd.", "iv.")):
        reason, rank = cross_rule(c.data, spec.id)
        if reason or spec.tier != "experimental":
            return reason, rank
    if spec.tier == "experimental":
        return "tier", rank
    if isinstance(c.data, Trial) and (reason := trial_exclusion(c.data, spec.id)):
        return reason, rank
    options = _options(spec.id, c)
    if spec.inference in {"placebo", "refit_placebo"} and "inference" not in options:
        # SDID permutes all treated units jointly, so a few donors give many placebos.
        # Too few still leave an honest unbounded interval.
        limits = {"synth.sdid": {"pool"}, "geo.lift": {"pool", "coarse"}}.get(spec.id, {"limited"})
        if limits & c.flags:
            return "pool" if "pool" in limits & c.flags else "donors", rank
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
    if name == "synth.sdid" and c.flags & {"pool", "coarse"} and "lone" not in c.flags:
        # Resampling cannot show the variance of a launch date with one unit.
        return {"inference": "bootstrap"}
    return {}


def _alternative(name: str, c: _Context, declared: Mapping[str, Any]) -> dict[str, Any]:
    """Estimate the declared metric and arm with another method."""
    accepted = signature(registry._functions[name]).parameters
    shared = {k: declared[k] for k in ("metric", "variant") if k in declared and k in accepted}
    return {**_options(name, c), **shared}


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
    if row.reason_key in ("graph", "several", "multiple"):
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


def _unidentified(plan: PlanReport, name: str, exc: NotIdentified, lang: str) -> PlanReport:
    """Explain why the chosen estimator could not identify the contrast."""
    zero = isinstance(exc, _ZeroFirstStage)
    detail = exc.check.text(lang) if isinstance(exc, _ZeroFirstStage) else str(exc)
    reason = f"{name} — {tr('study.unidentified', lang)} {detail}"
    columns = ["status", "reason", "reason_key"]
    plan.table.loc[plan.table.method == name, columns] = ["excluded", reason, "unidentified"]
    return replace(plan, recommended=None, missing=() if zero else (reason,))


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
    missing: tuple[str, ...] = ()
    if not recommended:
        # Reasons tied to this design say more than a list of unrelated methods.
        unrelated = t.reason_key.isin(["input", "design", "tier", "bayes"])
        missing = tuple(dict.fromkeys([*t.reason[~unrelated], *t.reason[unrelated]]))
        if hint := next_step(data, assignment, c.flags):
            missing = (tr("study." + hint, lang), *missing)
    if isinstance(data, Trial) and not recommended:
        c.checks.extend(trial_checks(data, set(t.reason_key)))
    if budget and not recommended:
        missing = tuple(dict.fromkeys((tr("study.budget", lang), *missing)))
        if isinstance(data, Trial) and assignment == "random":
            recommended = "experiment.budget_split"

    if reason:
        missing = tuple(dict.fromkeys((reason, *missing)))
    return PlanReport(t, recommended, tuple(c.checks), missing, c.start, c.source, sets), c
