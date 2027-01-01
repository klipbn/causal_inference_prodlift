"""Eligibility rules and estimator priorities, evaluated in declaration order."""

from fnmatch import fnmatchcase

import numpy as np

from ..core._tables import Table
from ..core.aggregates import Aggregates
from ..core.contracts import CrossSection, Panel, Trial, _DefaultCutoff


def _numeric(cs: CrossSection, column: str) -> bool:
    try:
        values = cs.data[column].to_numpy(dtype=float)
    except (TypeError, ValueError, OverflowError):
        return False
    return bool(np.isfinite(values).all())


def _observational(cs: CrossSection, name: str) -> str | None:
    """Mirror the input requirements of the adjustment estimators."""
    d = cs.treatment
    if not d or not _numeric(cs, d) or cs.data[d].nunique() < 2:
        return "treatment"
    if name != "obs.dml_plr" and not cs.data[d].isin([0, 1]).all():
        return "treatment"
    if name in ("obs.dml_irm", "obs.dml_plr", "obs.match") and (
        cs.weight or cs.cluster or not cs.covariates
    ):
        return "rows"
    if name == "obs.tmle" and not cs.data[cs.outcome].between(0, 1).all():
        return "params"
    return None


def next_step(data: Table, assignment: str, flags: set[str]) -> str | None:
    """Name the choice that would make a method available."""
    if assignment != "random":
        return None
    if isinstance(data, CrossSection):
        return "trial"
    if isinstance(data, Panel):
        return None if flags & {"none", "alone", "reversal"} else "waves"
    if isinstance(data, Trial):
        if len(data.metrics) > 1:
            return "metric"
        frame = data.data.table if isinstance(data.data, Aggregates) else data.data
        return "variant" if frame[data.variant].nunique() > 2 else None
    return None


def cross_rule(cs: CrossSection, name: str) -> tuple[str | None, int]:
    d = cs.treatment
    if name.startswith("obs."):
        reason = _observational(cs, name)
        return reason, 100 if reason else 0 if name == "obs.aipw" else 10
    if name.startswith("rdd."):
        if (
            not cs.running
            or isinstance(cs.cutoff, _DefaultCutoff)
            or not isinstance(cs.cutoff, (int, float, np.number))
            or not np.isfinite(cs.cutoff)
        ):
            return "cutoff", 100
        above = cs.data[cs.running] >= cs.cutoff
        if above.nunique() != 2:
            return "cutoff", 100
        if name == "rdd.local_randomization":
            return ("params" if not cs.covariates or cs.cluster or cs.weight else None), 10
        sharp = not d or np.array_equal(cs.data[d], above)
        if name == "rdd.fuzzy":
            if not d or not cs.data[d].isin([0, 1]).all() or cs.data[d].nunique() != 2:
                return "input", 100
            return None, 1 if sharp else 0
        return (None if sharp else "input"), 0
    if name.startswith("iv."):
        if not d or cs.weight or cs.cluster or not _numeric(cs, d):
            return "instrument", 100
        if name == "iv.shift_share":
            # Shares and shocks supply the instrument at declaration.
            return None, 10
        if not cs.instruments:
            return "instrument", 100
        if name.startswith("iv.dml_") and len(cs.instruments) != 1:
            return "instrument", 100
        if name == "iv.dml_iivm" and any(
            set(cs.data[col]) != {0, 1} for col in (d, *cs.instruments)
        ):
            return "instrument", 100
        return None, 0 if name == "iv.tsls" else 1
    return None, 10


# First applicable exclusion wins. Priority is independent of the registry order.
_EXCLUDE = (
    ("budget", "*", "budget", "experiment.budget_split"),
    ("no_waves", "did.staggered_random", "design", ""),
    ("none", "*", "none", ""),
    ("reversal", "*", "reversal", "did.switchers"),
    ("alone", "*", "alone", "series.*"),
    ("window_single", "did.two_by_two", "single", ""),
    ("single", "did.*", "single", ""),
    ("few", "did.*", "did_donors", ""),
    ("clusters", "did.*", "clusters", ""),
    ("pairs", "did.*", "pairs", ""),
    ("gaps", "did.two_by_two", "incomplete", ""),
    ("gaps", "did.switchers", "incomplete", ""),
    ("flat", "did.*", "flat", ""),
    ("flat", "series.*", "flat", ""),
    ("overlap", "did.att_gt", "overlap", ""),
    ("overlap", "did.two_by_two", "overlap", ""),
    ("lp_window", "did.lp", "event_window", ""),
    ("stack_window", "did.stacked", "event_window", ""),
    ("short", "synth.*", "short", ""),
    ("baseline", "*", "baseline", "did.two_by_two"),
    ("constant", "synth.*", "constant", ""),
    ("incomplete", "synth.*", "incomplete", "synth.robust"),
    ("treated_gaps", "synth.robust", "incomplete", ""),
    ("incomplete", "switchback.effect", "incomplete", ""),
    ("weights", "synth.sdid", "weights", ""),
    ("few", "synth.factor", "factor_cv", ""),
    ("few", "synth.sdid", "few", ""),
    ("many", "synth.sc", "one_only", ""),
    ("many", "synth.augmented", "one_only", ""),
    ("many", "synth.penalized", "one_only", ""),
    ("many", "synth.forward", "one_only", ""),
    ("multi", "did.two_by_two", "two", ""),
    ("panel", "synth.multi_outcome", "multiple", ""),
    ("weak_its", "series.its", "weak_its", ""),
    ("weak_series", "series.*", "weak_series", ""),
    ("state_history", "series.structural", "state_history", ""),
)
_PRIORITY = {
    "budget": ("experiment.budget_split",),
    "single": ("synth.sc", "synth.sdid"),
    "large": ("did.att_gt",),
    "small": ("synth.sdid", "synth.staggered", "did.att_gt"),
    "series": ("series.its", "series.structural"),
    "controls": ("series.structural", "series.its"),
}


def _rule(name: str, flags: set[str]) -> tuple[str | None, int]:
    if name == "bridge.causalpy.synthetic_control":
        return "bayes", 100
    for flag, pattern, key, exception in _EXCLUDE:
        if flag in flags and fnmatchcase(name, pattern) and not fnmatchcase(name, exception):
            return key, 100
    for flag, order in _PRIORITY.items():
        if flag in flags and name in order:
            return None, order.index(name)
    return None, 10
