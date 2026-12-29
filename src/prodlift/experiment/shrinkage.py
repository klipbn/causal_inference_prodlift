"""Normal-normal empirical Bayes for selecting launches."""

from collections.abc import Sequence

import numpy as np
from scipy.special import ndtri

from ..core._synthesis import ASSUMPTIONS, _claim, _moments
from ..core.effect import Effect, EffectTable, Interval
from ..core.registry import method

_PRIOR = (*ASSUMPTIONS, "exchangeable_effects")


@method(
    id="experiment.shrinkage",
    needs=EffectTable,
    estimands=("posterior_mean",),
    designs=("random",),
    assumptions=_PRIOR,
    references=("doi:10.1145/3219819.3219905", "arXiv:2402.17637"),
    tier="validated",
    coverage=("test_many.py::test_winners",),
    inference="empirical_bayes",
)
def shrinkage(effects: Sequence[Effect]) -> EffectTable:
    """Shrink exchangeable independent normal effects toward their pooled mean.

    Use all launches before selection. For variance v, retain tau²/(tau²+v)
    of the deviation from the random-effects mean. Posterior intervals
    integrate uncertainty of that mean under a flat prior, treating the
    DerSimonian-Laird variance estimate as fixed.

    Examples
    --------
    >>> e = Effect("experiment.mean", "y", "ATE", Interval(1, -1, 3), se=1)
    >>> shrinkage([e, e])[0].absolute.value
    1.0
    """
    x, v, tau2, _ = _moments(effects)
    w = 1 / (v + tau2)
    center = float(w @ x / w.sum())
    keep = tau2 * w
    values = center + keep * (x - center)
    errors = np.sqrt(keep * v + (1 - keep) ** 2 / w.sum())
    claim = _claim(effects)
    failed = tuple(c for e in effects for c in e.checks if c.critical and c.status == "fail")
    result = []
    for i, e in enumerate(effects):
        value, se = float(values[i]), float(errors[i])
        width = float(-ndtri(0.025) * se)
        result.append(
            Effect(
                "experiment.shrinkage",
                e.outcome,
                e.estimand,
                Interval(value, value - width, value + width),
                se=se,
                n=e.n,
                claim=claim,
                checks=(*e.checks, *(c for c in failed if c not in e.checks)),
                assumptions=(*e.assumptions, *_PRIOR),
                inference="empirical_bayes",
                meta={
                    "tau2": tau2,
                    "center": center,
                    "raw": float(x[i]),
                    "index": i,
                    "weight": float(keep[i]),
                },
            )
        )
    return EffectTable(result)
