"""Weighted linear models and k-class instrumental variables."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import f

from prodlift.core.errors import Check, invalid_field
from prodlift.stats._linear_anchor import anchor
from prodlift.stats._linear_cov import (
    Array,
    Codes,
    clusters,
    encode,
    leverage,
    nested,
    rank,
    sandwich,
    unidentified,
)
from prodlift.stats.demean import absorb as demean

__all__ = ["LinearFit", "Ridge", "TestResult", "ols", "tsls"]


@dataclass(frozen=True)
class TestResult:
    """Wald F statistic with numerator and denominator degrees of freedom."""

    statistic: float
    pvalue: float
    df_num: int
    df_den: int


@dataclass(frozen=True)
class LinearFit:
    """Input names are in design order. retained_names follows coef order.

    Influence rows sum to the score correction.

    X and resid are in unweighted within coordinates. For a restricted bootstrap
    use bread[:, j] / bread[j, j] for the restriction direction and mapping
    for the linear response to a residual shock. Cluster codes follow row order.
    """

    coef: Array
    cov: Array
    df: int
    resid: Array
    names: tuple[str, ...]
    retained_names: tuple[str, ...]
    influence: Array
    checks: tuple[Check, ...]
    X: Array
    weights: Array
    cluster: Codes | None
    k: int
    bread: Array
    mapping: Array
    absorbed: tuple[Codes, ...]

    @property
    def se(self) -> Array:
        """Standard errors, undefined for negative two-way variances."""
        with np.errstate(invalid="ignore"):
            return np.sqrt(self.cov.diagonal())

    @property
    def nobs(self) -> int:
        return len(self.resid)

    def test(self, R: ArrayLike, r: ArrayLike = 0.0) -> TestResult:
        """Test R beta = r via the joint Wald F statistic."""
        a = np.atleast_2d(np.asarray(R, float))
        b = np.asarray(r, float)
        if a.shape[1] != len(self.coef) or b.shape not in ((), (len(a),)):
            raise invalid_field("R, r")
        delta = a @ self.coef - b
        v = a @ self.cov @ a.T
        if not len(a) or np.linalg.matrix_rank(v) < len(a) or np.min(np.linalg.eigvalsh(v)) <= 0:
            raise unidentified()
        stat = float(delta @ np.linalg.solve(v, delta) / len(a))
        return TestResult(stat, float(f.sf(stat, len(a), self.df)), len(a), self.df)


def _matrix(X: ArrayLike) -> Array:
    x = np.asarray(X, float)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or not len(x) or not np.isfinite(x).all():
        raise invalid_field("X")
    return x


def _response(y: ArrayLike, n: int, weights: ArrayLike | None) -> tuple[Array, Array]:
    b = np.asarray(y, float)
    w = np.ones(n) if weights is None else np.asarray(weights, float)
    if b.shape != (n,) or not np.isfinite(b).all():
        raise invalid_field("y")
    if w.shape != (n,) or not np.isfinite(w).all() or np.min(w) <= 0:
        raise invalid_field("weights")
    return b, w


def _independent(x: Array, scale: Array) -> list[int]:
    # Reorthogonalize in input order to retain the first of duplicate columns.
    basis: list[Array] = []
    keep = []
    for i, col in enumerate(x.T):
        v = col.copy()
        for _ in range(2):
            for u in basis:
                v -= u * (u @ v)
        size = np.linalg.norm(v)
        if size > 1e-10 * scale[i]:
            basis.append(v / size)
            keep.append(i)
    return keep


def _warnings(dropped: list[str]) -> tuple[Check, ...]:
    if not dropped:
        return ()
    return (Check("linear.drop", "warn", params={"columns": ", ".join(dropped)}),)


def _finish(
    y: Array,
    x: Array,
    w: Array,
    names: tuple[str, ...],
    retained_names: tuple[str, ...],
    checks: tuple[Check, ...],
    vcov: str,
    cluster: ArrayLike | None,
    fe: tuple[Codes, ...],
    bread: Array,
    mapping: Array,
) -> LinearFit:
    n, p = x.shape
    groups = clusters(cluster, vcov, n)
    included = [g for g in fe if not any(nested(g, c) for c in groups)]
    k = p + rank(included)
    if n <= k or (groups and n <= p + rank(fe)):
        raise unidentified()
    df = min(int(np.max(g)) for g in groups) if groups else n - k
    coef = mapping @ y
    resid = y - x @ coef
    influence = mapping.T * resid[:, None]
    if vcov == "classic":
        cov = bread * ((resid * w) @ resid / (n - k))
    else:
        h = np.zeros(n)
        if vcov in ("HC2", "HC3"):
            h = leverage(fe, w) + np.einsum("ij,ji->i", x, mapping)
        cov = sandwich(vcov, influence, k, h, groups)
    return LinearFit(
        coef,
        cov,
        df,
        resid,
        names,
        retained_names,
        influence,
        checks,
        x,
        w,
        groups[0] if groups else None,
        k,
        bread,
        mapping,
        fe,
    )


def ols(
    y: ArrayLike,
    X: ArrayLike,
    *,
    weights: ArrayLike | None = None,
    absorb: Sequence[ArrayLike] = (),
    cluster: ArrayLike | None = None,
    vcov: str = "HC1",
    names: Sequence[str] | None = None,
) -> LinearFit:
    """Minimize sum w_i (y_i - X_i beta)^2 after weighted within projection.

    Supply an explicit intercept if needed. Classic inference assumes independent
    errors with variance proportional to inverse weight. CR1 assumes independent
    clusters. HC0-HC3 use the whitened design (MacKinnon and White, 1985).

    Examples
    --------
    >>> ols([1, 2, 3], [1, 2, 3]).coef.round(5).tolist()
    [1.0]
    """
    x = _matrix(X)
    n, p = x.shape
    b, w = _response(y, n, weights)
    labels = tuple(names) if names is not None else tuple(f"x{i}" for i in range(p))
    if len(labels) != p:
        raise invalid_field("names")
    fe = tuple(encode(g, n) for g in absorb)
    root = np.sqrt(w[:, None])
    precision_risk = False
    if fe:
        b, x, precision_risk = _within(b, x, fe, w)
    scale = np.linalg.norm(x * root, axis=0)
    keep = _independent(x * root, scale)
    if not keep:
        raise unidentified()
    dropped = [name for i, name in enumerate(labels) if i not in keep]
    checks = _warnings(dropped)
    if precision_risk:
        checks += (Check("linear.precision", "warn"),)
    x = x[:, keep]
    q, r = np.linalg.qr(x * root)
    inv = np.linalg.inv(r)
    return _finish(
        b,
        x,
        w,
        labels,
        tuple(labels[i] for i in keep),
        checks,
        vcov,
        cluster,
        fe,
        inv @ inv.T,
        (inv @ q.T) * root.T,
    )


def tsls(
    y: ArrayLike,
    endog: ArrayLike,
    exog: ArrayLike | None,
    instruments: ArrayLike,
    *,
    weights: ArrayLike | None = None,
    cluster: ArrayLike | None = None,
    vcov: str = "HC1",
    kappa: float = 1.0,
) -> LinearFit:
    """Solve X' (I - kappa M_Z) (y - X beta) = 0 in whitened coordinates.

    Exogenous columns precede endogenous columns and augment the instruments.
    At kappa=1 inference assumes relevant, exogenous instruments. HC0 gives
    the unadjusted robust IV sandwich using structural residuals.

    Examples
    --------
    >>> tsls([1, 2, 3], [1, 2, 3], None, [1, 1, 2]).coef.round(5).tolist()
    [1.0]
    """
    d, z = _matrix(endog), _matrix(instruments)
    n = len(d)
    a = np.empty((n, 0)) if exog is None else _matrix(exog)
    if len(a) != n or len(z) != n or not d.shape[1] or not np.isfinite(kappa):
        raise invalid_field("endog, exog, instruments, kappa")
    b, w = _response(y, n, weights)
    root = np.sqrt(w[:, None])
    x = np.column_stack((a, d))
    keep = _independent(x * root, np.linalg.norm(x * root, axis=0))
    if not any(i >= a.shape[1] for i in keep):
        raise unidentified()
    dropped = [f"x{i}" for i in range(x.shape[1]) if i not in keep]
    labels = tuple(f"x{i}" for i in range(x.shape[1]))
    x = x[:, keep]
    t = x * root
    q = _instrument_basis(a, z, root, keep, dropped)
    projected = (1 - kappa) * t + kappa * q @ (q.T @ t)
    gram = projected.T @ t
    if len(_independent(projected, np.linalg.norm(t, axis=0))) < len(gram) or np.linalg.matrix_rank(
        gram
    ) < len(gram):
        raise unidentified()
    bread = np.asarray(np.linalg.inv(gram), dtype=float)
    return _finish(
        b,
        x,
        w,
        labels,
        tuple(labels[i] for i in keep),
        _warnings(dropped),
        vcov,
        cluster,
        (),
        bread,
        (bread @ projected.T) * root.T,
    )


class Ridge:
    """Weighted standardized ridge with unpenalized intercept and GCV selection.

    Assumes a linear conditional mean and independent observations.

    Examples
    --------
    >>> Ridge().fit([[1], [2]], [3, 3]).predict([[4]]).tolist()
    [3.0]
    """

    def fit(self, X: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None) -> "Ridge":
        """Choose the penalty minimizing RSS / (n - trace(H))**2."""
        x = np.ascontiguousarray(_matrix(X))
        b, w = _response(y, len(x), sample_weight)
        w = w / w.mean()
        center = np.average(x, axis=0, weights=w)
        mean = float(np.average(b, weights=w))
        scale = np.sqrt(np.average((x - center) ** 2, axis=0, weights=w))
        scale[scale == 0] = 1
        design = (x - center) / scale * np.sqrt(w[:, None])
        # For one column the only singular value is its norm. Avoid a
        # backend-dependent Householder reduction for this common case.
        if design.shape[1] == 1:
            s = np.array([np.sqrt(np.sum(design * design))])
            u = design / s[0] if s[0] else design
            vt = np.ones((1, 1))
        else:
            u, s, vt = np.linalg.svd(design, full_matrices=False)
        target = (b - mean) * np.sqrt(w)
        # BLAS dot products can regroup terms depending on buffer alignment.
        response = np.sum(u * target[:, None], axis=0)

        def gcv(alpha: float) -> float:
            shrink = s**2 / (s**2 + alpha)
            err = target - np.sum(u * (shrink * response), axis=1)
            return float(np.sum(err * err) / max(len(x) - 1 - shrink.sum(), 1e-12) ** 2)

        self.alpha_ = float(min(np.logspace(-8, 6, 29) * len(x), key=gcv))
        self.coef_ = np.sum(vt.T * (response * s / (s**2 + self.alpha_)), axis=1) / scale
        self.intercept_ = mean - np.sum(center * self.coef_)
        return self

    def predict(self, X: ArrayLike) -> Array:
        """Predict in original response units."""
        x = _matrix(X)
        if x.shape[1] != len(self.coef_):
            raise invalid_field("X")
        return np.asarray(
            np.sum(np.ascontiguousarray(x) * self.coef_, axis=1) + self.intercept_, float
        )


def _instrument_basis(
    a: Array, z: Array, root: Array, keep: list[int], dropped: list[str]
) -> Array:
    controls = [i for i in keep if i < a.shape[1]]
    z = np.column_stack((a[:, controls], z)) * root
    instruments_kept = _independent(z, np.linalg.norm(z, axis=0))
    dropped.extend(
        f"z{i - len(controls)}"
        for i in range(len(controls), z.shape[1])
        if i not in instruments_kept
    )
    q = np.linalg.qr(z[:, instruments_kept])[0]
    return q


def _within(b: Array, x: Array, fe: tuple[Codes, ...], w: Array) -> tuple[Array, Array, bool]:
    values = np.column_stack((b, x))
    # anchor can mutate values. Compare within variation with the original resolution.
    threshold = np.sqrt(np.finfo(float).eps) * np.max(np.abs(values), axis=0)
    spread = np.ptp(values, axis=0)
    within = demean(anchor(values, fe), fe, w)
    # Ignore exactly absorbed effects unless even the input spans less than half the significand.
    amplitude = np.max(np.abs(within), axis=0)
    signal = np.where(amplitude > 0, amplitude, spread)
    precision_risk = bool(np.any((signal > 0) & (signal <= threshold)))
    b, x = within[:, 0], within[:, 1:]
    return b, x, precision_risk
