"""Difference-in-differences estimators."""

from .att_gt import att_gt
from .continuous import continuous
from .diagnostics import bacon, pretrend_power
from .etwfe import etwfe
from .honest import HonestResult, honest
from .imputation import imputation
from .interaction_weighted import interaction_weighted
from .lp import lp
from .stacked import stacked
from .switchers import switchers
from .triple import triple
from .twfe import twfe
from .two_by_two import two_by_two

__all__ = [
    "HonestResult",
    "att_gt",
    "bacon",
    "continuous",
    "etwfe",
    "honest",
    "imputation",
    "interaction_weighted",
    "lp",
    "pretrend_power",
    "stacked",
    "switchers",
    "triple",
    "twfe",
    "two_by_two",
]
