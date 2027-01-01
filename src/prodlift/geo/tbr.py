"""Time-based regression for a common geographic intervention."""

from collections.abc import Sequence
from dataclasses import replace

import numpy as np
from scipy.special import stdtr, stdtrit

from ..core.checks import Check
from ..core.contracts import Panel
from ..core.effect import Claim, Effect, Interval
from ..core.errors import NotIdentified, diagnostic, invalid_field
from ..core.registry import method
from ..stats._ar1 import contrast_error
from .lift import _ratio


@method(
    id="geo.tbr",
    needs=Panel,
    estimands=("ATT",),
    designs=("single_event",),
    inference="student",
    tier="validated",
    references=(
        "https://research.google/pubs/estimating-ad-effectiveness-using-geo-experiments-in-a-time-based-regression-framework/",
    ),
    assumptions=("geo.stable",),
    coverage=("test_geo_methods.py::test_geo_methods",),
)
def tbr(
    panel: Panel, spend: float | Sequence[float] | None = None, *, level: float = 0.95
) -> Effect:
    """Predict treated totals from control totals (Kerman, Wang & Vaver, 2017).

    A stable linear relationship with Gaussian errors gives a Student
    prediction interval for the sum including shared coefficient uncertainty.
    The paper assumes independent errors. Daily totals are rarely independent,
    so estimate their first-order autocorrelation and widen the interval by it.
    Absolute ATT is per treated cell. Spend follows geo.lift.

    Examples
    --------
    >>> from prodlift import sim
    >>> p = sim.panel(n=40, periods=12, start=8, treated=2, staggered=False).data
    >>> tbr(p, 100).iroas is not None
    True
    """
    if not 0 < level < 1:
        raise invalid_field("level")
    value, se, df, n, h, count, obs = _prediction(panel)
    margin = stdtrit(df, (1 + level) / 2) * se
    total = Interval(value, value - margin, value + margin)
    cells = count * h
    e = Effect(
        "geo.tbr",
        panel.outcome,
        "ATT",
        Interval(*(z / cells for z in total)),
        total=total,
        observed=obs,
        counterfactual=obs - value / cells,
        se=se / cells,
        level=level,
        p_value=2 * stdtr(df, -abs(value) / se) if se else None,
        inference="student",
        n={"pre": n, "post": h, "treated": count},
        claim=Claim.CAUSAL_IF,
        assumptions=("geo.stable",),
    )
    if spend is None:
        return e
    ratio, warning = _ratio(e, total, cells, spend)
    if warning:
        return e.with_checks(Check(warning, "warn", params={"summary": True}))
    return replace(e, meta={"iroas": None if ratio is None else list(ratio)})


def _prediction(panel: Panel) -> tuple[float, float, float, int, int, int, float]:
    a = panel.arrays()
    treated = (a.D == 1).any(axis=1)
    active = (a.D == 1).any(axis=0)
    post = active & ~a.launch.any(axis=0)
    pre = ~post & ~a.launch.any(axis=0)
    n, h = int(pre.sum()), int(post.sum())
    if (
        not h
        or n < 3
        or treated.all()
        or not np.isfinite(a.Y[:, pre | post]).all()
        or not np.array_equal(a.D, treated[:, None] & active)
        or not post[-h:].all()
        or not active[-int(active.sum()) :].all()
        or panel.denominator
        or panel.weight
    ):
        raise invalid_field("panel")
    x = a.Y[~treated].sum(axis=0)
    y = a.Y[treated].sum(axis=0)
    x = x - x[pre].mean()
    xx = x[pre] @ x[pre]
    if not xx:
        raise NotIdentified(diagnostic("geo.constant"))
    intercept = y[pre].mean()
    slope = x[pre] @ (y[pre] - intercept) / xx
    residual = y - intercept - slope * x
    # Each historical error moves the forecast of the sum through both coefficients.
    weights = np.where(post, 1.0, 0.0)
    weights[pre] = -h / n - x[pre] * x[post].sum() / xx
    design = np.column_stack((np.ones(n), x[pre]))
    se, df = contrast_error(design, residual[pre], weights)
    value = float(residual[post].sum())
    count = int(treated.sum())
    return value, se, df, n, h, count, float(y[post].sum()) / (count * h)
