"""Inverse probability weighted quantiles and joint Gaussian inference."""

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy.special import ndtri

from prodlift.core.contracts import CrossSection, Panel
from prodlift.core.effect import Effect, EffectTable, Interval, decide_claim
from prodlift.core.errors import DataProblem, NotIdentified
from prodlift.core.i18n import tr
from prodlift.core.registry import method
from prodlift.stats.logit import fit

Float = NDArray[np.float64]
ASSUMPTIONS = ("qte.selection",)


def grid(q: ArrayLike, level: float) -> Float:
    try:
        p = np.atleast_1d(np.asarray(q, float))
    except (ValueError, TypeError) as exc:
        raise DataProblem(tr("qte.options")) from exc
    if p.ndim != 1 or not p.size or not np.all((p > 0) & (p < 1)) or not 0 < level < 1:
        raise DataProblem(tr("qte.options"))
    return p


def _prefix_mass(weights: Float) -> Float:
    """Sum adjacent pairs recursively to limit roundoff at CDF jumps."""
    if len(weights) < 2:
        return weights.copy()
    mass = weights.copy()
    pairs = weights[::2][: len(weights) // 2] + weights[1::2]
    mass[1::2] = _prefix_mass(pairs)
    mass[2::2] += mass[1:-1:2]
    return mass


def quantile(y: Float, p: Float, w: Float, *, strict: bool = False) -> Float:
    order = np.argsort(y)
    cdf = _prefix_mass(w[order])
    cdf /= cdf[-1]
    # Resolve roundoff at jumps of the normalized empirical CDF.
    index = np.searchsorted(cdf, p + (1e-14 if strict else -1e-14))
    return np.asarray(y[order[index.clip(0, len(y) - 1)]], dtype=float)


def density(y: Float, x: Float, w: Float) -> Float:
    # Undersmooth to limit tail bias in the quantile influence function.
    w = w / w.sum()
    h = np.sqrt(w @ ((y - w @ y) ** 2)) * (w @ w) ** 0.28
    return np.asarray(
        np.maximum(
            np.exp(-0.5 * ((y[:, None] - x) / h) ** 2).T @ w / (h * np.sqrt(2 * np.pi)),
            np.finfo(float).tiny,
        ),
        dtype=float,
    )


def _band(scores: Float, level: float, seed: int) -> tuple[Float, float, float]:
    se = np.linalg.norm(scores, axis=0)
    z = float(ndtri((1 + level) / 2))
    if len(se) == 1:
        return se, z, z
    normalized = scores / np.where(se > 0, se, 1)
    # Draw from the covariance of the Gaussian multiplier process.
    vals, vecs = np.linalg.eigh(normalized.T @ normalized)
    draws = np.random.default_rng(seed).normal(size=(9999, len(se)))
    maxima = np.abs((draws * np.sqrt(vals.clip(0))) @ vecs.T).max(axis=1)
    return se, z, max(z, float(np.quantile(maxima, level)))


def result(
    data: CrossSection | Panel,
    q: ArrayLike,
    p: Float,
    a: Float,
    b: Float,
    scores: Float | None,
    bounds: tuple[Float, Float],
    level: float,
    seed: int,
    assumptions: tuple[str, ...],
    n: int,
    treated: int,
) -> Effect | EffectTable:
    cic = isinstance(data, Panel)
    name = "qte.changes_in_changes" if cic else "qte.effect"
    if scores is None:
        low, high = bounds
        value = se = np.full_like(p, np.nan)
        table = pd.DataFrame({"q": p, "low": low, "high": high})
    else:
        se, z, critical = _band(scores, level, seed)
        value = a - b
        low, high = value - z * se, value + z * se
        table = pd.DataFrame(
            {
                "q": p,
                "value": value,
                "se": se,
                "low": low,
                "high": high,
                "band_low": value - critical * se,
                "band_high": value + critical * se,
            }
        )
    fingerprint = data.fingerprint()
    rows = EffectTable(
        Effect(
            method=name,
            outcome=data.outcome,
            estimand=("QTT" if cic else "QTE") + f"({prob:g})",
            absolute=Interval(float(value[i]), float(low[i]), float(high[i])),
            observed=None if scores is None else float(a[i]),
            counterfactual=None if scores is None else float(b[i]),
            inference="bounds" if scores is None else "influence",
            level=level,
            se=None if scores is None else float(se[i]),
            n={"units": n, "treated": treated},
            assumptions=assumptions,
            claim=decide_claim(name, "staged" if cic else "self_selected", ()),
            tables={"quantiles": table},
            influence=scores,
            meta={"index": i, "fingerprint": fingerprint, "q": float(prob)},
        )
        for i, prob in enumerate(p)
    )
    return rows[0] if np.ndim(q) == 0 else rows


def _propensity(x: Float, d: Float) -> Float:
    if x.shape[1] == 1:
        return np.full_like(d, d.mean())
    # A saturated logit fits each stratum's treatment fraction exactly.
    # Solver residuals can otherwise move a quantile across a CDF jump.
    strata, group = np.unique(x, axis=0, return_inverse=True)
    if len(strata) <= x.shape[1] and np.linalg.matrix_rank(strata) == len(strata):
        group = group.ravel()
        rates = np.bincount(group, weights=d) / np.bincount(group)
        return np.asarray(rates[group], dtype=float)
    return fit(d, x).predict(x)


def _arm(
    y: Float, d: Float, x: Float, e: Float, p: Float, arm: int, ties: bool
) -> tuple[Float, Float, Float]:
    mask = d == arm
    v = y[mask]
    w = 1 / (e[mask] if arm else 1 - e[mask])
    w /= w.sum()
    point = quantile(v, p, w)
    score = np.zeros((len(y), len(p)))
    if ties:
        return point, quantile(v, p, w, strict=True), score
    score[mask] = w[:, None] * (p - (v[:, None] <= point)) / density(v, point, w)
    # Differentiate the IPW moment through the fitted logistic propensity.
    info = x.T @ ((e * (1 - e))[:, None] * x)
    gradient = x.T @ ((e - arm)[:, None] * score)
    score += ((d - e)[:, None] * x) @ np.linalg.pinv(info) @ gradient
    return point, point, score


@method(
    id="qte.effect",
    needs=CrossSection,
    estimands=("QTE",),
    designs=("self_selected",),
    assumptions=ASSUMPTIONS,
    references=("doi:10.1111/j.1468-0262.2007.00738.x",),
    tier="validated",
    coverage=("test_qte.py::test_qte",),
    inference="influence",
)
def effect(
    cs: CrossSection, *, q: ArrayLike, level: float = 0.95, seed: int = 0
) -> Effect | EffectTable:
    """Estimate Firpo (2007) marginal Q1(q) - Q0(q) by inverse propensity weighting.

    Assumes independent units, ignorability, overlap and correct logistic
    assignment given the supplied features. Continuous inference requires
    positive smooth densities. For ties return differences of the extremal
    weighted check-loss minimizers, without a point or sampling interval.
    Scalar q returns an Effect. A vector returns an EffectTable with pointwise
    intervals and simultaneous bands in each row's quantiles table.

    Examples
    --------
    >>> df = pd.DataFrame(dict(y=[1,2,3,4], d=[0,0,1,1]))
    >>> effect(CrossSection(df,"y","d"),q=.5).absolute.value
    2.0
    """
    p = grid(q, level)
    if not cs.treatment or cs.cluster or cs.weight:
        raise DataProblem(tr("qte.cs"))
    df = cs.data
    if not df[cs.treatment].isin([0, 1]).all():
        raise DataProblem(tr("qte.cs"))
    y = df[cs.outcome].to_numpy(float)
    d = df[cs.treatment].to_numpy(float)
    if min(d.sum(), len(d) - d.sum()) < 2:
        raise NotIdentified(tr("qte.overlap"))
    x = np.column_stack((np.ones(len(y)), df[list(cs.covariates)].to_numpy(float)))
    e = _propensity(x, d)
    if np.min(np.minimum(e, 1 - e)) < 1e-8:
        raise NotIdentified(tr("qte.overlap"))
    ties = any(len(np.unique(y[d == i])) < np.count_nonzero(d == i) for i in (0, 1))
    a, upper_a, s = _arm(y, d, x, e, p, 1, ties)
    b, upper_b, t = _arm(y, d, x, e, p, 0, ties)
    return result(
        cs,
        q,
        p,
        a,
        b,
        None if ties else s - t,
        (a - upper_b, upper_a - b),
        level,
        seed,
        ASSUMPTIONS,
        len(y),
        int(d.sum()),
    )
