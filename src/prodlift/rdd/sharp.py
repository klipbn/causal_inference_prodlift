"""Sharp regression discontinuity."""

from typing import Literal

import numpy as np
import pandas as pd
from scipy.stats import norm

from ..core.contracts import CrossSection
from ..core.effect import Effect, Interval, decide_claim
from ..core.errors import DataProblem, NotIdentified
from ..core.i18n import tr
from ..core.registry import method
from ._local import Array, side

_ASSUMPTIONS = ("rdd.continuity",)
Bandwidth = float | Literal["auto"]


def _bandwidth(value: Bandwidth) -> float:
    if value == "auto":
        raise DataProblem(tr("rdd.fixed"))
    if (
        not isinstance(value, (float, int))
        or isinstance(value, bool)
        or not np.isfinite(value)
        or value <= 0
    ):
        raise DataProblem(tr("rdd.options"))
    return float(value)


def _fit(
    cs: CrossSection, h: float, b: float, p: int, kernel: str, inference: str
) -> tuple[Array, Array, dict[str, int]]:
    if not cs.running or not np.isfinite(cs.cutoff):
        raise DataProblem(tr("rdd.running"))
    df = cs.data
    x = df[cs.running].to_numpy(float) - cs.cutoff
    y = df[cs.outcome].to_numpy(float)
    weights = df[cs.weight].to_numpy(float) if cs.weight else np.ones_like(x)
    n = {"rows": len(x)}
    scores = np.zeros((len(x), 2))
    estimates = np.zeros(2)
    active = abs(x) <= max(h, b)
    for name, mask, sign in [("left", x < 0, -1), ("right", x >= 0, 1)]:
        idx = np.flatnonzero(mask & active)
        idx = idx[np.argsort(x[idx])]
        fit = side(x[idx], y[idx], h, b, p, kernel, inference, weights[idx])
        scores[idx] = sign * fit.scores
        estimates += sign * fit.estimates
        n[name] = int(mask.sum())
        n["effective_" + name] = fit.effective
    if inference == "cluster":
        if not cs.cluster:
            raise DataProblem(tr("rdd.cluster"))
        codes, groups = pd.factorize(df.loc[active, cs.cluster])
        g = len(groups)
        if g < 2:
            raise NotIdentified(tr("rdd.cluster"))
        n["clusters"] = g
        # Aggregate signed scores jointly for clusters crossing the cutoff.
        grouped = np.zeros((g, 2))
        np.add.at(grouped, codes, scores[active])
        scores = grouped * np.sqrt(g / (g - 1))
    return estimates, scores, n


@method(
    id="rdd.sharp",
    needs=CrossSection,
    estimands=("RD",),
    designs=("threshold",),
    assumptions=_ASSUMPTIONS,
    references=("doi:10.3982/ECTA11757",),
    tier="certified",
    golden=("rd_iv.rd_senate",),
    coverage=("test_sharp.py::test_sharp_null",),
    inference="nn",
)
def sharp(
    cs: CrossSection,
    *,
    h: Bandwidth = "auto",
    b: Bandwidth = "auto",
    kernel: str = "triangular",
    p: int = 1,
    inference: str | None = None,
    level: float = 0.95,
    seed: int = 0,
) -> Effect:
    """Estimate the right-minus-left jump at the cutoff.

    Notes
    -----
    Requires smooth potential means and no sorting at the threshold.
    Calonico, Cattaneo and Titiunik (2014), doi:10.3982/ECTA11757.
    Supply positive bandwidths h and b for degree p and p+1 fits.
    Subtract the fitted leading bias before computing sandwich scores.
    Influence columns are conventional and corrected, by row for nn or
    hc0 and by group for cluster (default when cs.cluster is present).

    Examples
    --------
    >>> from prodlift import sim, rdd
    >>> rdd.sharp(sim.threshold().data, h=.45, b=.75).estimand
    'RD'
    """
    if inference is None:
        inference = "cluster" if cs.cluster else "nn"
    if (
        kernel not in ("triangular", "uniform", "epanechnikov")
        or inference not in ("nn", "cluster", "hc0")
        or not isinstance(p, int)
        or isinstance(p, bool)
        or p < 0
        or not 0 < level < 1
    ):
        raise DataProblem(tr("rdd.options"))
    values, scores, n = _fit(cs, _bandwidth(h), _bandwidth(b), p, kernel, inference)
    coef = values[[0, 1, 1]]
    se = np.linalg.norm(scores, axis=0)[[0, 0, 1]]
    width = norm.isf((1 - level) / 2) * se
    table = pd.DataFrame(
        {"coef": coef, "se": se, "low": coef - width, "high": coef + width},
        index=["conventional", "bias_corrected", "robust"],
    )
    value = float(coef[-1])
    error = float(se[-1])
    checks = cs.issues()
    return Effect(
        "rdd.sharp",
        cs.outcome,
        "RD",
        Interval(value, float(value - width[-1]), float(value + width[-1])),
        se=error,
        p_value=float(2 * norm.sf(abs(value) / error)) if error else None,
        level=level,
        inference=inference,
        n=n,
        claim=decide_claim("rdd.sharp", "threshold", checks),
        checks=checks,
        assumptions=_ASSUMPTIONS,
        tables={"estimates": table},
        influence=scores,
    )
