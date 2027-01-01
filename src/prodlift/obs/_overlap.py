"""Shared binary-treatment design diagnostics and Wald inference."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from ..core.checks import Check, Status
from ..core.contracts import CrossSection
from ..core.effect import Effect, Interval
from ..core.errors import NotIdentified, diagnostic, invalid_field
from ..stats._wald import wald

Vector = NDArray[np.float64]


@dataclass(frozen=True)
class Overlap:
    """Row-aligned final weights and diagnostics on the original population."""

    weights: Vector
    keep: NDArray[np.bool_]
    balance: pd.DataFrame
    groups: pd.DataFrame
    outside_fraction: float
    trimmed_fraction: float
    trim: float
    checks: tuple[Check, ...]

    @property
    def status(self) -> Status:
        return next(
            (s for s in ("fail", "warn") if any(c.status == s for c in self.checks)), "pass"
        )


def _vector(values: ArrayLike, n: int, name: str) -> Vector:
    try:
        v = np.array(values, dtype=float, copy=True)
    except (ValueError, TypeError) as exc:
        raise invalid_field(name) from exc
    if v.shape != (n,) or not np.isfinite(v).all() or (v < 0).any():
        raise invalid_field(name)
    return v


def _groups(d: Vector, w: Vector) -> pd.DataFrame:
    rows = []
    for group in (0, 1):
        v = w[d == group]
        if not v.size or not v.max():
            raise NotIdentified(diagnostic("obs.empty", group=str(group)))
        # Binary rescaling preserves exact half shares at the warning boundary.
        scaled = np.ldexp(v, -int(np.frexp(v.max())[1]))
        shares = scaled / scaled.sum()
        rows.append(
            {
                "n": len(v),
                "positive": np.count_nonzero(v),
                "ess": 1 / np.sum(shares**2),
                "min_weight": v.min(),
                "max_weight": v.max(),
                "max_share": shares.max(),
            }
        )
    return pd.DataFrame(rows, index=pd.Index([0, 1], name="treatment"))


def _balance(cs: CrossSection, d: Vector, base: Vector, w: Vector) -> pd.DataFrame:
    """Freeze the pooled within-arm SD before adjustment, including for binary X."""
    x = cs.data[list(cs.covariates)].to_numpy(float)
    # Binary scaling keeps squares bounded. Subtract a shared origin so the
    # difference of means never has to resolve a small gap at a large offset.
    exponent = np.frexp(np.abs(x).max(axis=0))[1]
    x = np.ldexp(x, -exponent)
    x -= (x.min(axis=0) + x.max(axis=0)) / 2
    arms = [d == 0, d == 1]
    means = []
    variances = []
    for arm in arms:
        centered = x[arm]
        b = base[arm] / base[arm].max()
        v = np.ldexp(w[arm], -int(np.frexp(w[arm].max())[1]))
        m = np.average(centered, axis=0, weights=b)
        means.append(np.stack([m, np.average(centered, axis=0, weights=v)]))
        denom = b.sum() - np.sum(b * b) / b.sum()
        variances.append(
            np.sum(b[:, None] * (centered - m) ** 2, axis=0) / denom
            if denom > 0
            else np.zeros_like(m)
        )
    delta = means[1] - means[0]
    sd = np.sqrt(np.mean(variances, axis=0))
    with np.errstate(divide="ignore", invalid="ignore"):
        smd = np.where(delta == 0, 0, delta / sd)
    return pd.DataFrame(
        {"before": smd[0], "after": smd[1], "sd": np.ldexp(sd, exponent)},
        index=pd.Index(cs.covariates, name="covariate"),
    )


def _support(x: Vector, d: Vector) -> NDArray[np.bool_]:
    a, b = x[d == 0], x[d == 1]
    return np.asarray((x < max(a.min(), b.min())) | (x > min(a.max(), b.max())), dtype=bool)


def _local_auc(ends: NDArray[np.intp], treated: Vector) -> float:
    """Leave one distinct value out and rank its local treatment probability.

    Use half a square-root bandwidth on each side in distinct-value ranks.
    This targets smooth or broad piecewise-constant regions. Narrow bands,
    arbitrary permutations of levels and interactions can escape detection.
    Never reverse the local score: systematic anti-prediction is not evidence
    of good held-out predictions.
    """
    n = len(ends)
    if n < 2:
        return 0.5
    radius = max(1, int(np.sqrt(n) / 2))
    i = np.arange(n)
    left, right = np.maximum(i - radius, 0), np.minimum(i + radius + 1, n)
    totals, positives = np.r_[0, ends], np.r_[0, treated]
    count, pos = np.diff(totals), np.diff(positives)
    neighbors = totals[right] - totals[left] - count
    scores = (positives[right] - positives[left] - pos) / neighbors

    # Pool tied predictions before counting concordant pairs.
    order = np.argsort(scores)
    starts = np.r_[0, np.flatnonzero(np.diff(scores[order])) + 1]
    a = np.add.reduceat(pos[order], starts)
    b = np.add.reduceat((count - pos)[order], starts)
    return float(a @ (2 * b.cumsum() - b) / (2 * a.sum() * b.sum()))


def _predictor_auc(
    x: Vector, d: Vector, *, categorical: bool = False, local: bool = False
) -> float:
    """Screen both feature directions and binary interval or category rules by empirical AUC.

    For a binary rule AUC equals balanced accuracy. The largest absolute
    difference in interval probabilities is the range of the two groups'
    CDF difference. Evaluate only at tie boundaries, including the final zero.
    """
    order = np.argsort(x)
    values = x[order]
    ends = np.r_[np.flatnonzero(values[1:] != values[:-1]) + 1, len(x)]
    treated = np.cumsum(d[order])[ends - 1]
    controls = ends - treated
    pairs = treated[-1] * controls[-1]
    # Each treated observation beats earlier controls and ties its own block.
    wins = np.diff(treated, prepend=0) @ (controls + np.r_[0, controls[:-1]])
    auc = wins / (2 * pairs)
    gap = treated * controls[-1] - controls * treated[-1]
    interval_auc = 0.5 + np.ptp(gap) / (2 * pairs)
    best = max(auc, 1 - auc, interval_auc)
    if local:
        best = max(best, _local_auc(ends, treated))
    if not categorical:
        return float(best)
    # Select levels with excess treated mass. Pool singletons into one
    # category so a unique identifier cannot memorize the assignments.
    mass = np.diff(gap, prepend=0)
    repeated = np.diff(ends, prepend=0) > 1
    variation = np.abs(mass[repeated]).sum() + abs(mass[~repeated].sum())
    category_auc = 0.5 + variation / (4 * pairs)
    return float(max(best, category_auc))


def _features(
    cs: CrossSection, d: Vector, p: Vector | None, post: tuple[str, ...]
) -> tuple[float, list[Check]]:
    """Use propensity support if supplied, otherwise intersect marginal ranges."""
    outside = np.zeros(len(d), dtype=bool) if p is None else _support(p, d)
    checks = []
    for name in cs.covariates:
        x = cs.data[name].to_numpy(float)
        if p is None:
            outside |= _support(x, d)
        score = _predictor_auc(x, d, categorical=True, local=True)
        if score >= 0.99:
            checks.append(
                Check(
                    "obs.predictor",
                    "warn",
                    statistic=float(score),
                    threshold=0.99,
                    params={"feature": name},
                )
            )
        if name in post or name == cs.mediator:
            checks.append(Check("obs.post_treatment", "warn", params={"feature": name}))
    return float(outside.mean()), checks


def diagnose(
    cs: CrossSection,
    *,
    weights: ArrayLike | None = None,
    propensity: ArrayLike | None = None,
    trim: float = 0,
    post_treatment: tuple[str, ...] = (),
) -> Overlap:
    """Combine adjustment multipliers with sampling weights once, then trim.

    Use the returned weights for estimation. keep is the inclusive propensity
    mask, independent of matching zeros. Kish ESS = (sum w)^2 / sum(w^2).
    Balance and ESS are descriptive criteria, not null hypothesis tests.
    """
    if not cs.treatment or not cs.data[cs.treatment].isin([0, 1]).all():
        raise invalid_field("treatment")
    if set(post_treatment) - set(cs.covariates):
        raise invalid_field("post_treatment")
    d = cs.data[cs.treatment].to_numpy(float)
    n = len(d)
    base = np.ones(n) if cs.weight is None else _vector(cs.data[cs.weight], n, "weight")
    with np.errstate(over="ignore"):
        w = base.copy() if weights is None else base * _vector(weights, n, "weights")
    if not np.isfinite(w).all():
        raise invalid_field("weights")
    p = None if propensity is None else _vector(propensity, n, "propensity")
    if p is not None and (p > 1).any():
        raise invalid_field("propensity")
    if not 0 <= trim < 0.5 or (trim and p is None):
        raise invalid_field("trim")
    keep = np.ones(n, dtype=bool) if p is None else (p >= trim) & (p <= 1 - trim)
    w[~keep] = 0
    groups = _groups(d, w)
    balance = _balance(cs, d, base, w)
    outside, checks = _features(cs, d, p, post_treatment)
    trimmed = float((~keep).mean())
    worst = float(balance.after.abs().max()) if len(balance) else 0.0
    ess = float(groups.ess.min())
    share = float(groups.max_share.max())
    checks.extend(
        [
            Check("obs.balance", "fail" if worst > 0.1 else "pass", True, worst, 0.1),
            Check("obs.ess", "fail" if ess < 2 else "pass", True, ess, 2),
            Check("obs.support", "fail" if outside == 1 else "pass", True, outside, 1),
            Check("obs.weights", "warn" if share > 0.5 else "pass", False, share, 0.5),
            Check("obs.trim", "warn" if trimmed else "pass", False, trimmed, trim),
        ]
    )
    return Overlap(w, keep, balance, groups, outside, trimmed, trim, tuple(checks))


def sandwich(cs: CrossSection, phi: Vector) -> float:
    """Return the standard error of summed contributions, CR1 for clusters."""
    if cs.cluster is None:
        return float(np.linalg.norm(phi))
    sums = np.bincount(pd.factorize(cs.data[cs.cluster])[0], weights=phi)
    g = len(sums)
    if g < 2:
        raise invalid_field("cluster")
    return float(np.linalg.norm(sums) * math.sqrt(g / (g - 1)))


def cluster_df(cs: CrossSection) -> float:
    """Return degrees of freedom from the arm with fewer clusters.

    With 8-20 simulated clusters, normal intervals covered 80-94% and these
    degrees of freedom gave 91-99%. They equal G - 1 when every cluster
    contains both arms.
    """
    if cs.cluster is None:
        return math.inf
    return float(cs.data.groupby(cs.treatment, observed=True)[cs.cluster].nunique().min() - 1)


def make_effect(
    cs: CrossSection,
    overlap: Overlap | None,
    *,
    method: str,
    estimand: str,
    estimate: float,
    se: float,
    level: float = 0.95,
    inference: str = "normal",
    influence: Vector | None = None,
    checks: tuple[Check, ...] = (),
    tables: Mapping[str, pd.DataFrame] | None = None,
    meta: Mapping[str, Any] | None = None,
    assumptions: tuple[str, ...] = (),
) -> Effect:
    """Build a Wald interval from a method-specific SE. Continuous PLR may omit overlap."""
    if not 0 < level < 1 or not np.isfinite([estimate, se]).all() or se < 0:
        raise invalid_field("estimate, se, level")
    df = cluster_df(cs)
    low, high, p = wald(estimate, se, level, df)
    details = dict(meta or {})
    frames = dict(tables or {})
    counts = {"observations": len(cs.data)}
    if cs.cluster is not None:
        counts["clusters"] = cs.data[cs.cluster].nunique()
        details["df"] = df
        if df < 1:
            note = {"summary": True}
            checks = (Check("study.cluster_replication", "fail", True, params=note), *checks)
    if overlap is not None:
        a = overlap
        frames.update(
            balance=a.balance,
            groups=a.groups,
            weights=pd.DataFrame({"weight": a.weights, "keep": a.keep}, index=cs.data.index),
        )
        details.update(
            trim=a.trim, trimmed_fraction=a.trimmed_fraction, outside_fraction=a.outside_fraction
        )
        counts.update(control=int(a.groups.positive[0]), treated=int(a.groups.positive[1]))
        checks = (*a.checks, *checks)
        if a.trimmed_fraction:
            estimand += f" (trim={a.trim}, {a.trim} <= e(X) <= {1 - a.trim})"
    return Effect(
        method,
        cs.outcome,
        estimand,
        Interval(estimate, low, high),
        se=se if df >= 1 else None,
        p_value=p,
        level=level,
        inference=inference,
        n=counts,
        assumptions=assumptions,
        checks=checks,
        tables=frames,
        influence=influence,
        meta=details,
    )
