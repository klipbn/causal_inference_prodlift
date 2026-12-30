"""Sensitivity of orthogonal scores to hidden confounding."""

from dataclasses import dataclass
from math import sqrt

import numpy as np
from scipy.stats import norm

from ..core.effect import Effect
from ..core.errors import invalid_field
from ..core.i18n import tr
from ..core.registry import method


@dataclass(frozen=True)
class DmlBound:
    bias: float
    low: float
    high: float
    message: str


@method(
    id="sens.dml_ovb",
    needs=Effect,
    kind="diagnostic",
    assumptions=("sens.riesz",),
    references=("arXiv:2112.13398",),
    tier="validated",
    coverage=("test_sens.py::test_hidden",),
)
def dml_ovb(effect: Effect, cf_y: float, cf_d: float) -> DmlBound:
    """Bound bias under worst-case alignment (arXiv:2112.13398).

    cf_y is the omitted share of short outcome residual variance and
    cf_d the omitted share of long Riesz variance. Use iid cross-fits.
    Limits include sampling uncertainty via the product influence score.

    Examples
    --------
    >>> import pandas as pd
    >>> from prodlift import CrossSection, obs
    >>> rng = np.random.default_rng(4)
    >>> data = pd.DataFrame(rng.normal(size=(100,3)),columns=list("ydx"))
    >>> fit = obs.dml_plr(CrossSection(data,"y","d",("x",)),seed=1)
    >>> dml_ovb(fit,.1,.1).bias > 0
    True
    """
    if not (0 <= cf_y <= 1 and 0 <= cf_d < 1):
        raise invalid_field("cf_y, cf_d")
    t = effect.tables.get("splits")
    if t is None or "sensitivity_product" not in t or t.empty:
        raise invalid_field("obs.dml_plr, obs.dml_irm")
    s = t.sensitivity_product
    if not np.all(np.isfinite(s) & (s > 0)):
        raise invalid_field("Riesz")
    bias = np.sqrt(s * cf_y * cf_d / (1 - cf_d))
    slope = bias / (2 * s)
    ends = []
    for sign in (-1, 1):
        bound = t.estimate + sign * bias
        variance = t.se**2 + slope**2 * t.product_variance + 2 * sign * slope * t.product_covariance
        center = float(bound.median())
        se = sqrt(max(0, float((variance + (bound - center) ** 2).median())))
        ends.append(center + sign * norm.ppf((1 + effect.level) / 2) * se)
    size = float(bias.median())
    return DmlBound(size, ends[0], ends[1], tr("sens.dml", bias=size, y=cf_y, d=cf_d))
