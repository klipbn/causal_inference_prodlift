"""Single endogenous regressor k-class estimators."""

import numpy as np
import pandas as pd
from scipy.linalg import eigvalsh

from prodlift.core.checks import Check
from prodlift.core.contracts import CrossSection
from prodlift.core.effect import Effect, Interval, _explained, _format_ar, decide_claim
from prodlift.core.errors import _ZeroFirstStage
from prodlift.core.registry import method
from prodlift.stats import linear
from prodlift.stats._linear_cov import unidentified

from .anderson_rubin import IntervalSet, invert
from .diagnostics import Stage, sargan, stage, strength

_ASSUMPTIONS = ("iv.exclusion", "iv.independence", "iv.relevance")


def _kappa(s: Stage) -> float:
    try:
        return float(eigvalsh(s.partial.T @ s.partial, s.residual.T @ s.residual)[0])
    except np.linalg.LinAlgError as exc:
        raise unidentified() from exc


def _exclusion(reason: str | None, confirmed: bool) -> Check:
    explained = confirmed is True and _explained(reason)
    return Check(
        "iv.exclusion" if explained else "iv.exclusion_missing",
        "pass" if explained else "fail",
        True,
        params={
            "summary": True,
            "assume_exclusion": confirmed is True,
            "reason": reason if explained else "",
        },
    )


def _share(s: Stage, checks: list[Check], meta: dict[str, object]) -> tuple[str, ...]:
    """Estimate the additive change in uptake under a constant conditional first stage."""
    d = s.yd[:, 1]
    if s.z.shape[1] != 1 or not np.isin(s.z, [0, 1]).all() or not np.isin(d, [0, 1]).all():
        return _ASSUMPTIONS
    z = s.z[:, 0]
    if s.x.shape[1] == 1:
        share = float(d[z == 1].mean() - d[z == 0].mean())
    else:
        # Frisch–Waugh–Lovell, using the same QR basis as the strength test.
        share = float(s.fitted[0, 1] / (s.q[:, 0] @ z)) if not np.array_equal(d, z) else 1.0
    if 0 < share <= 1:
        meta["complier_share"] = share
    else:
        checks.append(Check("iv.share_invalid", "fail", True, params={"summary": True}))
    assumptions = (*_ASSUMPTIONS, "iv.monotonicity")
    if s.x.shape[1] > 1:
        return (*assumptions, "iv.overlap", "iv.additive_stage")
    return assumptions


def _confidence_set(s: Stage, robust: bool, f_df: int | None, level: float) -> IntervalSet:
    ar = invert(s, robust, f_df, level)
    # QR roundoff can leave a tiny projection even for orthogonal columns.
    if np.linalg.norm(s.fitted[:, 1]) <= np.finfo(float).eps * len(s.yd) * np.linalg.norm(
        s.partial[:, 1]
    ):
        params = {
            "ar": ar.parts,
            "level": level,
            "en": _format_ar(ar.parts, "en"),
            "ru": _format_ar(ar.parts, "ru"),
        }
        raise _ZeroFirstStage(Check("iv.zero_stage", "fail", critical=True, params=params))
    return ar


def _estimate(
    cs: CrossSection,
    name: str,
    robust: bool,
    exclusion: str | None,
    f_df: int | None,
    assume_exclusion: bool,
    level: float,
) -> Effect:
    s = stage(cs)
    y, d = s.yd.T
    k = s.z.shape[1]
    ar = _confidence_set(s, robust, f_df, level)
    kappa = _kappa(s) if name == "iv.liml" and k > 1 else 1.0
    fit = linear.tsls(y, d, s.x, s.z, vcov="HC0" if robust else "classic", kappa=kappa)
    ols = linear.ols(y, np.column_stack((s.x, d)), vcov="classic")
    beta, se = float(fit.coef[-1]), float(fit.se[-1])
    low, high = ar.parts[0] if len(ar.parts) == 1 else (np.nan, np.nan)
    check = strength(s)
    checks = [check, _exclusion(exclusion, assume_exclusion), *cs.issues()]
    v = s.residual[:, 1]
    first = (
        check.statistic
        if robust
        else float((s.fitted[:, 1] @ s.fitted[:, 1]) * s.df / (v @ v) / k)
        if v @ v
        else np.inf
    )
    meta: dict[str, object] = {
        "ar": ar.parts,
        "kappa": kappa,
        "first_stage_f": first,
        "ols": (float(ols.coef[-1]), float(ols.se[-1])),
    }
    assumptions = _share(s, checks, meta)
    if k > 1:
        test = sargan(s, fit.resid)
        checks.append(test)
        meta["sargan_p"] = test.params["p"]
    if len(ar.parts) != 1:
        checks.append(Check("iv.disconnected", "fail", True, params={"summary": True}))
    return Effect(
        name,
        cs.outcome,
        "IV",
        Interval(beta, low, high),
        level=level,
        se=se,
        n={"rows": len(y)},
        inference="Anderson-Rubin HC1" if robust else "Anderson-Rubin F",
        claim=decide_claim(name, "instrument", checks),
        assumptions=assumptions,
        checks=tuple(checks),
        meta=meta,
        tables={"anderson_rubin": pd.DataFrame(ar.parts, columns=["low", "high"])},
    )


@method(
    id="iv.tsls",
    needs=CrossSection,
    tier="certified",
    golden=("rd_iv.card",),
    coverage=("test_iv.py::test_iv",),
    inference="Anderson-Rubin HC1",
    estimands=("IV",),
    designs=("instrument",),
    assumptions=_ASSUMPTIONS,
    references=("doi:10.2307/2951620",),
)
def tsls(
    cs: CrossSection,
    *,
    robust: bool = True,
    exclusion: str | None = None,
    f_df: int | None = None,
    assume_exclusion: bool = False,
    level: float = 0.95,
    seed: int = 0,
) -> Effect:
    """Estimate (X'Pz X)^-1 X'Pz y with relevant, exogenous excluded instruments.

    The default pairs HC0 SE with HC1 Anderson-Rubin inference.
    With robust=False, f_df overrides only the Anderson-Rubin F quantile
    denominator degrees of freedom (default: residual degrees of freedom).
    Exclusion is a user assumption that these data cannot verify. A conditional
    claim needs explicit confirmation and a written rationale.
    Example: tsls(cs, assume_exclusion=True, exclusion="Only participants see the offer")
    """
    return _estimate(cs, "iv.tsls", robust, exclusion, f_df, assume_exclusion, level)


@method(
    id="iv.liml",
    needs=CrossSection,
    tier="certified",
    golden=("rd_iv.card",),
    coverage=("test_iv.py::test_iv",),
    inference="Anderson-Rubin HC1",
    estimands=("IV",),
    designs=("instrument",),
    assumptions=_ASSUMPTIONS,
    references=("doi:10.2307/2951620", "doi:10.1214/aoms/1177730090"),
)
def liml(
    cs: CrossSection,
    *,
    robust: bool = True,
    exclusion: str | None = None,
    f_df: int | None = None,
    assume_exclusion: bool = False,
    level: float = 0.95,
    seed: int = 0,
) -> Effect:
    """Use the minimum residual variance ratio as k in I - k Mz.

    Requires exogeneity, exclusion and relevance. Equals 2SLS in just identification.
    With robust=False, f_df overrides only the Anderson-Rubin F quantile
    denominator degrees of freedom (default: residual degrees of freedom).
    Exclusion is a user assumption that these data cannot verify. A conditional
    claim needs explicit confirmation and a written rationale.
    Example: liml(cs, assume_exclusion=True, exclusion="Only participants see the offer")
    """
    return _estimate(cs, "iv.liml", robust, exclusion, f_df, assume_exclusion, level)
