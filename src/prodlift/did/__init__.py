"""Difference-in-differences estimators."""

from .att_gt import att_gt
from .continuous import continuous
from .diagnostics import bacon, pretrend_power
from .imputation import imputation
from .switchers import switchers
from .triple import triple
from .two_by_two import two_by_two

__all__ = [
    "att_gt",
    "bacon",
    "continuous",
    "imputation",
    "pretrend_power",
    "switchers",
    "triple",
    "two_by_two",
]
