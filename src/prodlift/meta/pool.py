"""Inverse-variance synthesis and between-study variation."""

from collections.abc import Sequence
from math import sqrt

from scipy.special import ndtr, ndtri, stdtr, stdtrit

from ..core._synthesis import ASSUMPTIONS, _claim, _moments
from ..core.effect import Effect, EffectTable, Interval
from ..core.errors import DataProblem
from ..core.i18n import tr
from ..core.registry import method as register


@register(
    id="meta.pool",
    needs=EffectTable,
    estimands=("pooled",),
    assumptions=ASSUMPTIONS,
    references=("doi:10.1016/0197-2456(86)90046-2", "doi:10.1002/sim.791"),
    tier="validated",
    coverage=("test_many.py::test_pool",),
    inference="hartung_knapp",
)
def pool(effects: Sequence[Effect], method: str = "random") -> Effect:
    """Pool independent comparable absolute effects on a common scale.

    DerSimonian-Laird estimates tau² as max(0, (Q-df)/C). Random
    effects use weights 1/(v+tau²), Hartung-Knapp residual scaling and
    t(k-1). Fixed effects use 1/v and normal inference. I² is a fraction.

    Examples
    --------
    >>> e = Effect("experiment.mean", "y", "ATE", Interval(1, -1, 3), se=1)
    >>> pool([e, e], "fixed").absolute.value
    1.0
    """
    if method not in ("random", "fixed"):
        raise DataProblem(tr("meta.method"))
    x, v, tau2, i2 = _moments(effects)
    random = method == "random"
    w = 1 / (v + tau2) if random else 1 / v
    value = float(w @ x / w.sum())
    df = len(x) - 1
    scale = float(w @ (x - value) ** 2) / df if random else 1.0
    se = sqrt(scale / w.sum())
    critical = -stdtrit(df, 0.025) if random else -ndtri(0.025)
    width = float(critical * se)
    z = -abs(value / se) if se else 0.0
    p = 2 * (stdtr(df, z) if random else ndtr(z))
    return Effect(
        "meta.pool",
        effects[0].outcome,
        effects[0].estimand,
        Interval(value, value - width, value + width),
        se=se,
        p_value=float(p) if se else None,
        inference="hartung_knapp" if random else "inverse_variance",
        n={"studies": len(x)},
        assumptions=ASSUMPTIONS,
        claim=_claim(effects),
        checks=tuple(c for e in effects for c in e.checks),
        meta={"tau2": tau2, "i2": i2, "weights": (w / w.sum()).tolist()},
    )
