"""Invert reduced-form tests without dividing by first-stage estimates."""

from dataclasses import dataclass
from decimal import Context, Decimal, localcontext
from math import inf, isfinite

import numpy as np
from scipy.linalg import eigvals
from scipy.stats import chi2, f

from prodlift.core.contracts import CrossSection
from prodlift.core.errors import invalid_field
from prodlift.core.registry import method

from .diagnostics import Array, Stage, stage


@dataclass(frozen=True)
class IntervalSet:
    """Union of closed finite endpoints and possibly unbounded tails."""

    parts: tuple[tuple[float, float], ...]

    def __contains__(self, value: float) -> bool:
        return isfinite(value) and any(lo <= value <= hi for lo, hi in self.parts)


_ALL = IntervalSet(((-inf, inf),))
_EMPTY = IntervalSet(())


def _quadratic(a: float, b: float, c: float) -> IntervalSet:
    """Solve a t² + b t + c <= 0, including linear and repeated roots."""
    if a == 0:
        if b == 0:
            return _ALL if c <= 0 else _EMPTY
        return IntervalSet(((-inf, -c / b),) if b > 0 else ((-c / b, inf),))
    # Binary64 inputs have at most 767 significant decimal digits. Keep both
    # products exact so cancellation cannot change the discriminant's sign.
    with localcontext(Context(prec=1600)) as ctx:
        x, y, z = (Decimal.from_float(float(v)) for v in (a, b, c))
        disc = y * y - 4 * x * z
        if disc < 0:
            return _ALL if a < 0 else _EMPTY
        ctx.prec = 50
        if disc == 0:
            root = float(-y / (2 * x))
            return _ALL if a < 0 else IntervalSet(((root, root),))
        q = -(y + disc.sqrt().copy_sign(y)) / 2
        lo, hi = sorted((float(q / x), float(z / q)))
    return IntervalSet(((lo, hi),) if a > 0 else ((-inf, lo), (hi, inf)))


def _matrix_set(a: Array, b: Array, c: Array) -> IntervalSet:
    """Invert the PSD condition V(t) - score(t) score(t)' / critical >= 0.

    Linearize the quadratic matrix polynomial to find every finite boundary.
    Between consecutive roots the inertia is constant.
    """
    eye = np.eye(len(a))
    zero = np.zeros_like(a)
    roots = eigvals(np.block([[zero, eye], [-c, -b]]), np.block([[eye, zero], [zero, a]]))
    cuts = sorted(
        {float(r.real) for r in roots if np.isfinite(r) and abs(r.imag) < 1e-8 * (1 + abs(r.real))}
    )
    parts: list[tuple[float, float]] = []

    def accepts(t: float) -> bool:
        vals = np.linalg.eigvalsh((a * t + b) * t + c)
        return bool(vals[0] >= -1e-12 * np.max(abs(vals)))

    for lo, hi in zip([-inf, *cuts], [*cuts, inf], strict=True):
        test = (lo + hi) / 2
        if lo == -inf:
            test = 0.0 if hi == inf else hi - abs(hi) - 1
        elif hi == inf:
            test = lo + abs(lo) + 1
        if accepts(test):
            if parts and parts[-1][1] == lo:
                lo = parts.pop()[0]
            parts.append((lo, hi))
        elif hi != inf and accepts(hi):
            parts.append((hi, hi))
    return IntervalSet(tuple(parts))


def invert(s: Stage, robust: bool, f_df: int | None = None, level: float = 0.95) -> IntervalSet:
    if not 0 < level < 1:
        raise invalid_field("level")
    if f_df is not None and (robust or type(f_df) is not int or f_df <= 0):
        raise invalid_field("f_df")
    k = s.q.shape[1]
    if robust and k > 1:
        y, d = s.fitted.T
        u, v = (s.q * s.residual[:, 0, None], s.q * s.residual[:, 1, None])
        scale = len(u) / s.df * chi2.ppf(level, k)
        cross = np.outer(y, d) - scale * (u.T @ v)
        return _matrix_set(
            scale * (v.T @ v) - np.outer(d, d), cross + cross.T, scale * (u.T @ u) - np.outer(y, y)
        )
    if not robust:
        return _classic(s, f.ppf(level, k, s.df if f_df is None else f_df))
    errors = s.q * s.residual
    scale = len(errors) * chi2.ppf(level, 1) / s.df
    return _region(s.fitted, errors, scale)


def _classic(s: Stage, critical_f: float) -> IntervalSet:
    """Invert the partial F test at a supplied critical value."""
    return _region(s.fitted, s.residual, s.q.shape[1] * critical_f / s.df)


def _region(fitted: Array, errors: Array, scale: float) -> IntervalSet:
    m = fitted.T @ fitted - scale * (errors.T @ errors)
    return _quadratic(m[1, 1], -2 * m[0, 1], m[0, 0])


@method(
    id="iv.anderson_rubin",
    needs=CrossSection,
    kind="diagnostic",
    tier="certified",
    golden=("rd_iv.card.anderson_rubin_ci_HC1", "rd_iv.card.anderson_rubin_ci_classic"),
    coverage=("test_iv.py::test_diagnostics",),
    references=("doi:10.1214/aoms/1177730090",),
)
def anderson_rubin(
    cs: CrossSection,
    *,
    robust: bool = True,
    f_df: int | None = None,
    level: float = 0.95,
    seed: int = 0,
) -> IntervalSet:
    """Invert the joint test of excluded instruments for Y - beta D.

    Assumes independent observations and exogenous excluded instruments.
    HC1 uses asymptotic chi-square, classic uses homoskedastic F.
    With robust=False, f_df overrides only the F quantile denominator df
    (default: residual df). Residual variance always uses complete cases.
    Example: 0 in anderson_rubin(cs)
    """
    return invert(stage(cs), robust, f_df, level)
