"""Bounded logistic targeting."""

from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import brentq
from scipy.special import expit, logit

from ..core.contracts import CrossSection
from ..core.effect import Effect
from ..core.errors import invalid_field
from ..core.registry import method
from ._overlap import Vector
from .aipw import _ASSUMPTIONS, _TARGETS, _estimate


def _target(
    y: Vector,
    d: Vector,
    m1: Vector,
    m0: Vector,
    h1: Vector,
    h0: Vector,
    w: Vector,
    bounds: tuple[float, float],
    att: bool,
) -> tuple[Vector, Vector]:
    lo, hi = bounds
    scale = hi - lo

    def offset(m: Vector) -> Vector:
        return np.asarray(logit(np.clip((m - lo) / scale, 1e-8, 1 - 1e-8)), dtype=float)

    a, b = offset(m1), offset(m0)
    clever = np.where(d, 0 if att else h1, -h0)
    initial = np.where(d, a, b)

    def score(e: float) -> float:
        return float((w * clever) @ ((y - lo) / scale - expit(initial + e * clever)))

    limit = 64 / np.min(abs(clever[clever != 0]))
    eps = brentq(score, -limit, limit)
    return (y if att else lo + scale * expit(a + eps * h1), lo + scale * expit(b - eps * h0))


@method(
    id="obs.tmle",
    tier="validated",
    needs=CrossSection,
    estimands=_TARGETS,
    designs=("self_selected",),
    assumptions=_ASSUMPTIONS,
    references=("doi:10.2202/1557-4679.1043",),
    coverage=("test_aipw.py::test_robustness",),
    inference="influence",
)
def tmle(
    cs: CrossSection,
    *,
    outcome_model: Any = None,
    propensity_model: Any = None,
    folds: ArrayLike = 5,
    repeats: int = 5,
    trim: float = 0.01,
    estimand: str = "ATE",
    seed: int = 0,
    level: float = 0.95,
    bounds: tuple[float, float] = (0, 1),
) -> Effect:
    """Target bounded means by logistic fluctuation (doi:10.2202/1557-4679.1043).

    Requires exchangeability, overlap and known outcome bounds. The
    contrast is bounded by plus or minus the outcome range. Supply custom
    models again for replay. Diagnostics use the split nearest the median.

    Examples
    --------
    >>> import pandas as pd
    >>> df = pd.DataFrame(dict(y=[0,1,1,0]*10,d=[0,0,1,1]*10,x=[0,1]*20))
    >>> tmle(CrossSection(df,"y","d",("x",)), folds=1).estimand
    'ATE'
    """
    lo, hi = bounds
    if not np.isfinite(bounds).all() or lo >= hi or not cs.data[cs.outcome].between(lo, hi).all():
        raise invalid_field("bounds")
    return _estimate(
        cs,
        outcome_model,
        propensity_model,
        folds,
        repeats,
        trim,
        estimand,
        seed,
        level,
        _target,
        bounds,
    )
