"""Moment matching and positive experimental lift for media mix models."""

import math
import warnings
from collections.abc import Sequence
from decimal import Context, Decimal, localcontext
from typing import Any

import pandas as pd

from ..core.checks import Check
from ..core.effect import Effect
from ..core.errors import DataProblem
from ..core.i18n import tr
from ..core.registry import method

__all__ = ["lift_tests", "roi_prior"]


class _Prior(tuple[float, float]):
    attrs: dict[str, Any]


def _number(value: object) -> float:
    if (
        isinstance(value, (bool, str, bytes))
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise DataProblem(tr("mmm.input"))
    return float(value)


def _measurement(effect: Effect) -> tuple[float, float]:
    if not isinstance(effect, Effect):
        raise DataProblem(tr("mmm.input"))
    y = _number(effect.absolute.value)
    if y <= 0:
        raise DataProblem(tr("mmm.positive"))
    se = _number(effect.se)
    if se <= 0:
        raise DataProblem(tr("mmm.input"))
    return y, se


def _context(effects: Sequence[Effect], period: str | None, geo: str | None) -> dict[str, Any]:
    experiments = tuple({"period": e.meta.get("period"), "geo": e.meta.get("geo")} for e in effects)
    checks = []
    for row, experiment in enumerate(experiments):
        for key, target in (("period", period), ("geo", geo)):
            if target is not None and experiment[key] != target:
                check = Check(
                    "mmm." + key,
                    "warn",
                    params={"row": row, "actual": experiment[key], "target": target},
                )
                warnings.warn(check.text(), stacklevel=3)
                checks.append(check)
    return {"experiments": experiments, "checks": tuple(checks)}


@method(
    id="bridge.mmm.roi_prior",
    needs=Effect,
    kind="model",
    tier="validated",
    coverage=("test_mmm.py::test_transport",),
    assumptions=("Positive incremental revenue and fixed spend in the same currency",),
    references=("https://github.com/google/meridian",),
)
def roi_prior(
    effect: Effect, spend: float, *, mmm_period: str | None = None, mmm_geo: str | None = None
) -> _Prior:
    """Match the first two moments of Meridian's media ROI prior.

    Use total incremental revenue in absolute.value and its SE, both in
    the currency of the fixed incremental spend. For mean m and SD s,
    log variance is log(1 + (s/m)**2). Use Meridian backend precision:
    loc, scale = map(backend.np_float_dtype, prior), then construct
    PriorDistribution(roi_m=backend.tfd.LogNormal(loc, scale)).
    The matched ROI mean and SD are revenue/spend and SE/spend.
    Converting back to currency amplifies float rounding. At 10 million
    the float spacing already exceeds 1e-9, so a uniform absolute
    tolerance of 1e-9 in currency units cannot be guaranteed.
    Tuple attrs retain period, geo and any MMM mismatch checks.

    Examples
    --------
    >>> from prodlift import Interval
    >>> e = Effect("experiment.mean", "sales", "total", Interval(80,60,100), se=10)
    >>> mu, sigma = roi_prior(e, 40)
    >>> round(math.exp(mu + sigma**2 / 2), 6)
    2.0
    """
    y, se = _measurement(effect)
    cost = _number(spend)
    if cost <= 0:
        raise DataProblem(tr("mmm.input"))
    # Round only the final log parameters. Adding one would erase tiny ratios.
    with localcontext(Context(prec=50)) as ctx:
        revenue = Decimal(y)
        squared = (Decimal(se) / revenue) ** 2
        ctx.prec += max(0, -squared.adjusted())
        variance = (1 + squared).ln()
        mu = (revenue / Decimal(cost)).ln() - variance / 2
        sigma = float(variance.sqrt())
    if sigma == 0:
        raise DataProblem(tr("mmm.input"))
    prior = _Prior((float(mu), sigma))
    prior.attrs = _context([effect], mmm_period, mmm_geo)
    return prior


@method(
    id="bridge.mmm.lift_tests",
    needs=Effect,
    kind="model",
    tier="validated",
    coverage=("test_mmm.py::test_transport",),
    assumptions=("Positive lift from an increase in channel spend in matching units",),
    references=("https://github.com/pymc-labs/pymc-marketing",),
)
def lift_tests(
    effects: Sequence[Effect],
    channel: str | Sequence[str],
    x: float | Sequence[float],
    delta_x: float | Sequence[float],
    *,
    mmm_period: str | None = None,
    mmm_geo: str | None = None,
) -> pd.DataFrame:
    """Export positive lift measurements for PyMC-Marketing.

    Supply baseline spend x and a positive increase delta_x in channel
    units. Scalars repeat across effects. Absolute estimates and SEs
    must use the target's units. See attrs["experiments"] for period
    and geo from each Effect.meta and attrs["checks"] for mismatches
    with the optional MMM labels (exact equality).

    Examples
    --------
    >>> from prodlift import Interval
    >>> e = Effect("experiment.mean", "sales", "total", Interval(80,60,100), se=10)
    >>> lift_tests([e], "tv", 0, 40)["delta_y"].tolist()
    [80.0]
    """
    n = len(effects)

    def column(value: object) -> list[Any]:
        if isinstance(value, Sequence) and not isinstance(value, str):
            if len(value) != n:
                raise DataProblem(tr("mmm.input"))
            return list(value)
        return [value] * n

    rows = []
    for effect, name, start, change in zip(
        effects, column(channel), column(x), column(delta_x), strict=True
    ):
        baseline, increment = _number(start), _number(change)
        if not isinstance(name, str) or not name.strip() or baseline < 0 or increment <= 0:
            raise DataProblem(tr("mmm.input"))
        rows.append((name, baseline, increment, *_measurement(effect)))
    if not rows:
        raise DataProblem(tr("mmm.input"))
    frame = pd.DataFrame(rows, columns=["channel", "x", "delta_x", "delta_y", "sigma"])
    frame.attrs.update(_context(effects, mmm_period, mmm_geo))
    return frame
