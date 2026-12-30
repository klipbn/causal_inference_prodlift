"""Rosenbaum sensitivity analysis for a matched sign test."""

from dataclasses import dataclass
from math import inf

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import beta, binom

from ..core.effect import Effect
from ..core.errors import invalid_field
from ..core.i18n import tr
from ..core.registry import method


@dataclass(frozen=True)
class Rosenbaum:
    gamma: float
    p_value: float
    message: str


@method(
    id="sens.rosenbaum",
    needs=Effect,
    kind="diagnostic",
    tier="validated",
    coverage=("test_sens.py::test_null_diagnostics",),
    assumptions=("sens.pairs",),
    references=("doi:10.1007/978-1-4757-3692-2",),
)
def rosenbaum(effect: Effect | ArrayLike) -> Rosenbaum:
    """Invert the one-sided matched sign test for a positive effect.

    Independent disjoint pairs, treated minus control. Ignore zero ties.
    Gamma bounds within-pair treatment odds ratios. Use alpha = .05.

    Examples
    --------
    >>> rosenbaum([1.,2.,3.]).gamma
    1.0
    """
    if isinstance(effect, Effect):
        pairs = effect.tables.get("pairs")
        diff = effect.tables.get("differences")
        if (
            pairs is None
            or diff is None
            or len(pairs) != len(diff)
            or np.unique(pairs[["treated", "control"]]).size != 2 * len(pairs)
        ):
            raise invalid_field("disjoint pairs")
        effect = diff.difference.to_numpy()
    x = np.asarray(effect, dtype=float)
    n = int(np.count_nonzero(x))
    if x.ndim != 1 or not n or not np.isfinite(x).all():
        raise invalid_field("pair differences")
    positive = int((x > 0).sum())
    p = float(binom.sf(positive - 1, n, 0.5))
    prob = float(beta.ppf(0.05, positive, n - positive + 1)) if p < 0.05 else 0.5
    gamma = prob / (1 - prob) if prob < 1 else inf
    return Rosenbaum(gamma, p, tr("sens.gamma" if p < 0.05 else "sens.null", gamma=gamma))
