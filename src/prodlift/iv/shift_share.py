"""Exposure-robust inference for common shocks."""

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy.stats import t

from ..core.checks import Check
from ..core.contracts import CrossSection
from ..core.effect import Effect, Interval
from ..core.errors import DataProblem
from ..core.i18n import tr
from ..core.registry import method
from ..stats._linear_cov import unidentified
from .anderson_rubin import _region
from .diagnostics import Array, strength_check
from .tsls import _exclusion

_ASSUMPTIONS = ("iv.shocks", "iv.exclusion", "iv.relevance")


def _aggregate(
    cs: CrossSection, shares: ArrayLike, shocks: ArrayLike
) -> tuple[Array, Array, Array]:
    try:
        s = np.asarray(shares, float)
        g = np.asarray(shocks, float)
        yd = cs.data[[cs.outcome, cs.treatment]].to_numpy(float)
    except (TypeError, ValueError, KeyError) as exc:
        raise DataProblem(tr("iv.exposure")) from exc
    if (
        cs.weight
        or cs.cluster
        or g.ndim != 1
        or s.shape != (len(yd), len(g))
        or not np.isfinite(g).all()
        or not np.isfinite(yd).all()
        or not np.isfinite(s).all()
        or (s < 0).any()
        or (s.sum(1) > 1 + 1e-10).any()
    ):
        raise DataProblem(tr("iv.exposure"))
    mass = s.sum(0)
    keep = mass > 0
    if keep.sum() < 3 or np.ptp(g[keep]) == 0 or np.ptp(yd[:, 1]) == 0:
        raise unidentified()
    # Control for total exposure when shares do not exhaust the local economy.
    x = np.column_stack((np.ones(len(s)), cs.data[list(cs.covariates)], s.sum(1)))
    residual = yd - x @ np.linalg.lstsq(x, yd, rcond=None)[0]
    return mass[keep], g[keep], s[:, keep].T @ residual / mass[keep, None]


@method(
    id="iv.shift_share",
    needs=CrossSection,
    designs=("instrument",),
    estimands=("IV",),
    assumptions=_ASSUMPTIONS,
    references=("arXiv:1806.01221",),
    tier="experimental",
    coverage=("test_shift_share.py::test_shift_share",),
    inference="Anderson-Rubin HC3",
)
def shift_share(
    cs: CrossSection,
    shares: ArrayLike,
    shocks: ArrayLike,
    *,
    level: float = 0.95,
    assume_exclusion: bool = False,
    exclusion: str | None = None,
    seed: int = 0,
) -> Effect:
    """Estimate IV from independent quasi-random shocks and predetermined shares.

    Borusyak, Hull and Jaravel, equation (10). Aggregate residualized outcomes
    and treatments by shock. Weight by exposure mass and use HC3 with a
    small-sample t reference. Effective count is inverse exposure concentration.
    Shares are in row order and each column corresponds to one shock.

    Examples
    --------
    >>> df = pd.DataFrame(dict(y=[1,3,4,9], d=[0,1,2,3]))
    >>> shift_share(CrossSection(df,"y","d"), np.eye(4), [0,2,3,4]).n["shocks"]
    4
    """
    if not 0 < level < 1:
        raise DataProblem(tr("iv.exposure"))
    mass, g, yd = _aggregate(cs, shares, shocks)
    w = mass / mass.sum()
    fitted, beta, errors, se, strength = _shock_scores(w, g, yd)
    ar = _region(fitted[None, :], errors, t.ppf((1 + level) / 2, len(g) - 2) ** 2)
    bounds = ar.parts[0] if len(ar.parts) == 1 else (np.nan, np.nan)
    checks = [strength, _exclusion(exclusion, assume_exclusion), *cs.issues()]
    if len(ar.parts) != 1:
        checks.append(Check("iv.disconnected", "fail", True, params={"summary": True}))
    return Effect(
        "iv.shift_share",
        cs.outcome,
        "IV",
        Interval(beta, *bounds),
        se=float(se),
        level=level,
        inference="Anderson-Rubin HC3",
        n={"rows": len(cs.data), "shocks": len(g)},
        checks=tuple(checks),
        assumptions=_ASSUMPTIONS,
        tables={"anderson_rubin": pd.DataFrame(ar.parts, columns=["low", "high"])},
        meta={
            "ar": ar.parts,
            "effective_shocks": float(1 / (w @ w)),
            "first_stage_f": strength.statistic,
        },
    )


def _shock_scores(w: Array, g: Array, yd: Array) -> tuple[Array, float, Array, float, Check]:
    z = g - w @ g
    zz = w @ z**2
    if zz <= 0:
        raise unidentified()
    leverage = w * (1 + z**2 / zz)
    if max(leverage) >= 1:
        raise unidentified()
    centered = yd - w @ yd
    score = w * z
    fitted = score @ centered
    a, b = fitted
    if abs(b) <= np.finfo(float).eps * np.linalg.norm(score) * np.linalg.norm(centered[:, 1]):
        raise unidentified()
    beta = a / b
    errors = (score / (1 - leverage))[:, None] * (centered - np.outer(z, fitted / zz))
    se = np.linalg.norm(errors[:, 0] - beta * errors[:, 1]) / abs(b)
    variance = errors[:, 1] @ errors[:, 1]
    strength = strength_check(b * b / variance if variance else np.inf)
    return fitted, beta, errors, se, strength
