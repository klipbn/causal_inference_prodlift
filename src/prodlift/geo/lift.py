"""Incremental revenue per unit of advertising expenditure."""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

import numpy as np
from scipy.special import ndtri

from ..core import registry
from ..core._replay import _estimator
from ..core.checks import Check
from ..core.contracts import Panel
from ..core.effect import Effect, Interval
from ..core.errors import invalid_field
from ..core.registry import method as register
from ..stats.delta import relative


def _ratio(
    e: Effect, total: Interval, cells: int, spend: float | Sequence[float]
) -> tuple[Interval | None, str | None]:
    if isinstance(spend, Sequence):
        if len(spend) != 3:
            raise invalid_field("spend")
        cost, sd, cov = spend
    else:
        cost, sd, cov = spend, 0.0, 0.0
    if not np.isfinite([cost, sd, cov]).all() or sd < 0:
        raise invalid_field("spend")
    if abs(cost) <= max(np.finfo(float).eps, sd * abs(ndtri((1 - e.level) / 2))):
        return None, "geo.weak"
    if sd == 0:
        if cov != 0:
            raise invalid_field("spend")
        low, high = sorted((total.low / cost, total.high / cost))
        return Interval(total.value / cost, low, high), None
    if e.se is None:
        return None, "geo.no_se"
    r = relative(total.value, cost, [[(cells * e.se) ** 2, cov], [cov, sd**2]], level=e.level)
    return (None, "geo.weak") if r is None else (Interval(*r), None)


@register(
    id="geo.lift",
    needs=Panel,
    estimands=("ATT",),
    designs=("single_event",),
    inference="placebo",
    tier="validated",
    references=("arXiv:1812.09970", "doi:10.1111/j.2517-6161.1954.tb00159.x"),
    assumptions=("geo.donors",),
    coverage=("test_geo.py::test_geo_lift",),
    golden=("synth.sdid",),
)
def lift(
    panel: Panel,
    spend: float | Sequence[float] | None = None,
    method: str = "synth.sdid",
    *,
    params: Mapping[str, Any] | None = None,
) -> Effect:
    """Estimate lift and iROAS with unaffected donors and a panel estimator.

    Use an additive per-treated-cell ATT with equal cell weights. Multiply
    by treated cells for total revenue. Spend is incremental campaign spend
    or (estimate, standard error, covariance with total incremental revenue).
    Fixed spend rescales the original confidence interval. For estimated
    spend, Fieller (1954) assumes joint normality. An unbounded ratio or
    missing effect standard error in that case yields None and a warning.

    Examples
    --------
    >>> from prodlift import sim
    >>> p = sim.panel(n=40, periods=12, start=8, treated=1, staggered=False).data
    >>> lift(p, 100).iroas is not None
    True
    """
    if method == "geo.lift":
        raise invalid_field("method")
    options, _ = _estimator(method, params)
    a = panel.arrays()
    e = registry._functions[method](
        panel if registry.lookup(method).needs is Panel else a, **options
    )
    if not isinstance(e, Effect):
        raise invalid_field("method")
    cells = int(np.count_nonzero((a.D == 1) & ~a.launch & np.isfinite(a.Y)))
    if not cells:
        raise invalid_field("treated")
    total = Interval(*(x * cells for x in e.absolute))
    r, warning = (None, None) if spend is None else _ratio(e, total, cells, spend)
    if warning is not None:
        e = e.with_checks(Check(warning, "warn", params={"summary": True}))
    return replace(
        e,
        total=total,
        assumptions=(*e.assumptions, "geo.donors"),
        meta={**e.meta, "iroas": None if r is None else list(r)},
    )
