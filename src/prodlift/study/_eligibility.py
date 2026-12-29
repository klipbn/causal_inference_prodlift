"""Eligibility rules and estimator priorities, evaluated in declaration order."""

from fnmatch import fnmatchcase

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
    for flag, pattern, key, exception in _EXCLUDE:
        if flag in flags and fnmatchcase(name, pattern) and not fnmatchcase(name, exception):
            return key, 100
    for flag, order in _PRIORITY.items():
        if flag in flags and name in order:
            return None, order.index(name)
    return None, 10
