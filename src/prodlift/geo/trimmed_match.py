"""Paired geographic experiments with residual trimming."""

import math

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.special import stdtr, stdtrit

from ..core.contracts import Trial
from ..core.effect import Claim, Effect, Interval
from ..core.errors import NotIdentified, diagnostic, invalid_field
from ..core.registry import method

Vector = NDArray[np.float64]


def _differences(pairs: Trial, response: str, spend: str) -> tuple[Vector, Vector]:
    f = pairs.data
    key = pairs.strata
    if (
        not isinstance(f, pd.DataFrame)
        or not key
        or response == spend
        or not {response, spend} <= set(f)
    ):
        raise invalid_field("pairs")
    c = f[pairs.variant] == pairs.control
    a, b = f.loc[c].set_index(key), f.loc[~c].set_index(key)
    if (
        len(a) < 3
        or len(a) != len(b)
        or not a.index.is_unique
        or not b.index.is_unique
        or not a.index.isin(b.index).all()
        or f[pairs.variant].nunique() != 2
    ):
        raise invalid_field("pairs")
    try:
        cols = [spend, response]
        d = b.loc[a.index, cols].to_numpy(float) - a[cols].to_numpy(float)
    except (ValueError, TypeError) as exc:
        raise invalid_field("pairs") from exc
    if not np.isfinite(d).all():
        raise invalid_field("pairs")
    return d[:, 0], d[:, 1]


def _regions(x: Vector, y: Vector, m: int) -> tuple[Vector, Vector, NDArray[np.intp]]:
    # Between crossings the order of all residuals is fixed.
    if not m:
        return np.array([-np.inf]), np.array([np.inf]), np.arange(len(x))[None, :]
    i, j = np.triu_indices(len(x), 1)
    mask = x[i] != x[j]
    cuts = np.unique((y[i] - y[j])[mask] / (x[i] - x[j])[mask])
    edges = np.r_[-np.inf, cuts, np.inf]
    if not cuts.size:
        return edges[:-1], edges[1:], np.argsort(y)[None, :]
    mid = np.r_[
        cuts[0] - max(1, abs(cuts[0])),
        cuts[:-1] / 2 + cuts[1:] / 2,
        cuts[-1] + max(1, abs(cuts[-1])),
    ]
    # Only swaps at a trimming or winsorization boundary change the sums.
    starts = []
    orders = []
    chunk = max(1, 250_000 // len(x))
    for start in range(0, len(mid), chunk):
        order = np.argsort(y - mid[start : start + chunk, None] * x, axis=1)
        boundary = order[:, [m - 1, m, -m - 1, -m]]
        change = np.r_[True, np.any(boundary[1:] != boundary[:-1], axis=1)]
        starts.append(start + np.flatnonzero(change))
        orders.append(order[change])
    edges = np.r_[edges[np.concatenate(starts)], np.inf]
    return edges[:-1], edges[1:], np.concatenate(orders)


def _bounds(
    lo: Vector, hi: Vector, sx: Vector, sy: Vector, wx: Vector, wy: Vector, k: int, level: float
) -> tuple[float, float]:
    # Invert (5.6) on each region. Include accepted knots and both
    # quadratic roots so disconnected confidence sets retain their hull.
    scale = k / (k - 1) * stdtrit(k - 1, (1 + level) / 2) ** 2
    a = sx**2 - scale * (wx * wx).sum(axis=1)
    b = sx * sy - scale * (wx * wy).sum(axis=1)
    c = sy**2 - scale * (wy * wy).sum(axis=1)
    if a[0] <= 0 or a[-1] <= 0:
        return -np.inf, np.inf
    disc = b * b - a * c
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.sqrt(disc)
        knots = np.where((a * lo - 2 * b) * lo + c <= 0, lo, np.nan)
        roots = np.array([(b - r) / a, (b + r) / a, np.where(a == 0, c / (2 * b), np.nan), knots])
    valid = roots[(roots >= lo) & (roots <= hi) & np.isfinite(roots)]
    if not valid.size:
        return -np.inf, np.inf
    return float(valid.min()), float(valid.max())


def _fit(
    x: Vector, y: Vector, m: int, lo: Vector, hi: Vector, order: NDArray[np.intp], level: float
) -> tuple[float, Interval, float, float] | None:
    k = len(x) - 2 * m
    keep = order[:, m : m + k]
    sx, sy = x[keep].sum(axis=1), y[keep].sum(axis=1)
    roots = np.divide(sy, sx, out=np.full_like(sx, np.nan), where=sx != 0)
    candidates = np.unique(roots[(roots >= lo) & (roots <= hi)])
    if not candidates.size:
        return None
    residual = np.sort(y - candidates[:, None] * x, axis=1)[:, m : m + k]
    point = float(candidates[np.abs(residual + residual[:, ::-1]).sum(axis=1).argmin()])
    idx = order[:, np.clip(np.arange(len(x)), m, len(x) - 1 - m)]
    wx, wy = x[idx], y[idx]
    wx -= wx.mean(axis=1, keepdims=True)
    wy -= wy.mean(axis=1, keepdims=True)
    args = lo, hi, sx, sy, wx, wy, k
    l, h = _bounds(*args, 0.5)
    low, high = _bounds(*args, level)
    if not np.isfinite(high - low):
        return None
    i = int(np.searchsorted(hi, 0))
    sd = np.linalg.norm(wy[i]) * math.sqrt(k / (k - 1))
    p = 2 * stdtr(k - 1, -abs(sy[i]) / sd) if sd else float(sy[i] == 0)
    j = int(np.searchsorted(hi, point))
    se = np.linalg.norm(wy[j] - point * wx[j]) * math.sqrt(k / (k - 1)) / abs(sx[j])
    return h - l, Interval(point, min(point, low), max(point, high)), float(se), float(p)


@method(
    id="geo.trimmed_match",
    needs=Trial,
    estimands=("iROAS",),
    designs=("random",),
    inference="trimmed_t",
    tier="validated",
    references=("arXiv:1908.02922", "arXiv:2105.07060"),
    assumptions=("geo.pairs",),
    coverage=("test_geo_methods.py::test_geo_methods",),
)
def trimmed_match(
    pairs: Trial, response: str, spend: str, *, trim: float | None = None, level: float = 0.95
) -> Effect:
    """Estimate iROAS under randomized within-pair assignment and symmetric errors.

    Supply a Trial with one treated and one control geo per stratum and
    additive response and spend columns. Solve the trimmed residual equation
    and invert the winsorized t statistic (arXiv:1908.02922, sections 5–6).
    Trim ceil(n * trim) pairs per tail. By default choose between zero and
    5% by minimum 50% interval width. Plug-in intervals ignore selection.

    Examples
    --------
    >>> from prodlift import Trial, Mean
    >>> f = pd.DataFrame(dict(g=[1,2,3]*2,d=[0]*3+[1]*3,x=[0]*3+[1]*3,y=[0]*3+[1,2,3]))
    >>> p = Trial(f, "d", 0, (Mean("y","y"), Mean("x","x")), strata="g")
    >>> trimmed_match(p, "y", "x").absolute.value
    2.0
    """
    x, y = _differences(pairs, response, spend)
    n = len(x)
    if not 0 < level < 1 or trim is not None and not 0 <= trim < 0.5:
        raise invalid_field("level/trim")
    counts = [0, math.ceil(n * 0.05)] if trim is None and n >= 4 else [math.ceil(n * (trim or 0))]
    if n - 2 * max(counts) < 2:
        raise invalid_field("trim")
    fits = []
    for m in counts:
        result = _fit(x, y, m, *_regions(x, y, m), level)
        if result is not None:
            fits.append((*result, m))
    if not fits:
        raise NotIdentified(diagnostic("geo.weak"))
    _, interval, se, p, m = min(fits, key=lambda r: r[0])
    return Effect(
        "geo.trimmed_match",
        response,
        "iROAS",
        interval,
        se=se,
        p_value=p,
        level=level,
        inference="trimmed_t",
        n={"pairs": n, "trimmed_per_tail": m},
        claim=Claim.CAUSAL_IF,
        assumptions=("geo.pairs",),
        meta={"trim": m / n, "iroas": list(interval)},
    )
