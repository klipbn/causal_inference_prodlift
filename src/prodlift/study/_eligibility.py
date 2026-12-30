"""Eligibility rules and estimator priorities, evaluated in declaration order."""

from fnmatch import fnmatchcase

import numpy as np

from ..core.contracts import CrossSection, _DefaultCutoff


def cross_rule(cs: CrossSection, name: str) -> tuple[str | None, int]:
    d = cs.treatment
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
        if not d or cs.weight or cs.cluster:
            return "instrument", 100
        try:
            treatment = cs.data[d].to_numpy(dtype=float)
        except (TypeError, ValueError, OverflowError):
            return "instrument", 100
        if not np.isfinite(treatment).all():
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
