import numpy as np

from ..core.contracts import CrossSection
from ..core.effect import Effect
from ..core.registry import method
from ..stats.linear import ols
from ._overlap import Vector, diagnose, make_effect, sandwich
from .ipw import _correction, _inputs, _propensity


@method(
    tier="certified",
    id="obs.regression",
    needs=CrossSection,
    estimands=("ATE", "ATT", "ATO"),
    designs=("self_selected",),
    assumptions=("obs.exchangeability", "obs.linear"),
    references=("arXiv:1208.2301",),
    golden=(
        "observational.nhefs.g_formula_ate",
        "observational.nsw.cps_ols",
        "observational.nsw.experiment_regression_adjusted",
    ),
    coverage=("test_obs.py::test_obs_null",),
    inference="sandwich",
)
def regression(
    cs: CrossSection,
    estimand: str = "ATE",
    *,
    pooled: bool = False,
    level: float = 0.95,
    post_treatment: tuple[str, ...] = (),
) -> Effect:
    """Average fitted arm contrasts under exchangeability and linear outcome models.

    Standardize separate regressions (Lin, arXiv:1208.2301) over all rows,
    treated rows or the logistic overlap population. Set pooled=True for
    common slopes and a constant contrast. The sandwich includes variation
    in both fitted slopes and the standardization population.

    Examples
    --------
    >>> import pandas as pd
    >>> cs=CrossSection(pd.DataFrame(dict(y=[1,2,3,4],a=[0,0,1,1])),"y","a")
    >>> round(regression(cs).absolute.value)
    2
    """
    x, d, y, w = _inputs(cs, estimand)
    p = _propensity(x, d, w) if estimand == "ATO" else None
    overlap = diagnose(cs, propensity=p, post_treatment=post_treatment)
    assumptions: tuple[str, ...] = ("obs.exchangeability", "obs.linear")
    if p is not None:
        assumptions += ("obs.logistic",)
    if pooled:
        fit = ols(y, np.column_stack([x, d]), weights=w, vcov="HC0")
        value = fit.coef[-1]
        phi = fit.influence[:, -1]
    else:
        value, phi = _standardize(x, d, y, w, p, estimand)
    return make_effect(
        cs,
        overlap,
        method="obs.regression",
        estimand=estimand,
        estimate=float(value),
        se=sandwich(cs, phi),
        influence=phi,
        inference="sandwich",
        level=level,
        assumptions=assumptions,
    )


def _standardize(
    x: Vector, d: Vector, y: Vector, w: Vector, p: Vector | None, estimand: str
) -> tuple[float, Vector]:
    target = w * d if estimand == "ATT" else w
    if p is not None:
        target = w * p * (1 - p)
    share = target / target.sum()
    center = share @ x
    phi = np.zeros_like(y)
    contrast = np.zeros_like(y)
    for arm, sign in ((1, 1), (0, -1)):
        rows = d == arm
        fit = ols(y[rows], x[rows], weights=w[rows], vcov="HC0")
        contrast += sign * (x @ fit.coef)
        phi[rows] = sign * (fit.influence @ center)
    value = share @ contrast
    direct = share * (contrast - value)
    phi += direct
    if p is not None:
        phi += _correction(x, d, w, p, direct * (1 - 2 * p))
    return value, phi
