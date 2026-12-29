"""Difference-in-differences estimators.

Pointwise intervals and two-sided tests use Student's t with G - 1 degrees
of freedom below 30 independent clusters and a Gaussian reference otherwise,
except att_gt which uses Student throughout and reports raw R did SE.
This approximation does not guarantee valid inference with few treated
clusters. Uniform bands use the multiplier bootstrap. Only randomized
computations use seed, which is recorded for replay by every estimator.

Diagnostics are deterministic. Bacon decomposes a point estimate without
an interval. Honest and pretrend_power inherit the input Effect's level.
"""

from .att_gt import att_gt
from .continuous import continuous
from .diagnostics import bacon, pretrend_power
from .etwfe import etwfe
from .honest import HonestResult, honest
from .imputation import imputation
from .interaction_weighted import interaction_weighted
from .lp import lp
from .stacked import stacked
from .staggered_random import staggered_random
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
    "staggered_random",
    "switchers",
    "triple",
    "twfe",
    "two_by_two",
]
