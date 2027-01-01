"""Inference for a single intervention with refittable synthetic controls."""

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from ..core.effect import Interval
from ..core.errors import NotIdentified, invalid_field
from ..core.i18n import tr
from ..stats.simplex import solve
from ._fit import Fit, fit


@dataclass(frozen=True)
class Result:
    model: Fit
    interval: Interval
    p: float | None
    minimum: float | None
    tables: dict[str, pd.DataFrame]
    se: float | None = None


def _rank(f: Fit, table: pd.DataFrame) -> Result:
    ratios = table.iloc[:, 1].to_numpy()
    tied = np.isclose(ratios, ratios[0], rtol=1e-9, atol=0)
    p = float(np.mean((ratios >= ratios[0]) | tied)) if len(table) > 1 else None
    return Result(
        f,
        Interval(f.mean(f.gap, f.post), np.nan, np.nan),
        p,
        1 / len(table) if p is not None else None,
        {"placebo": table},
    )


def _space(f: Fit) -> Result:
    ids = f.arrays.units[np.r_[f.target, f.donors]]
    ratios = [f.ratio()]
    if len(f.donors) > 1:
        ratios.extend(f.placebo(j).ratio() for j in range(len(f.donors)))
    return _rank(f, pd.DataFrame({"unit": ids[: len(ratios)], "rmspe_ratio": ratios}))


def _time(f: Fit) -> Result:
    """Compare with every pre-only window of the same length, refitting each time."""
    n, m = int(f.pre.sum()), int(f.post.sum())
    if n <= m:
        raise NotIdentified(tr("sc.short"))
    idx = np.arange(len(f.pre))
    starts = [int(np.flatnonzero(f.post)[0])]
    scores = [abs(f.mean(f.gap, f.post))]
    for k in range(1, n - m + 1):
        model = fit(f.arrays, f.target, f.donors, idx < k, (idx >= k) & (idx < k + m), None)
        scores.append(abs(model.mean(model.gap, model.post)))
        starts.append(k)
    return _rank(f, pd.DataFrame({"start": f.arrays.periods[starts], "absolute_gap": scores}))


def _windows(u: np.ndarray, m: int) -> np.ndarray:
    windows = np.lib.stride_tricks.sliding_window_view(np.r_[u, u[: m - 1]], m)
    return np.asarray(np.sqrt(np.mean(windows**2, axis=1)), dtype=np.float64)


def _possible(u: np.ndarray, v: np.ndarray, dy: np.ndarray, m: int, alpha: float) -> bool:
    """Bound the cyclic rank throughout a shift interval, including refits."""
    # The residual of Euclidean projection is firmly nonexpansive. Weight
    # its inequalities against both endpoints by 1-t and t. The squared
    # distance from the residual chord is at most t(1-t) du' (dy-du).
    du = v - u
    error = np.sqrt(max(0.0, du @ (dy - du)) / m) / 2

    # Bound squared score differences in the quadratic Bernstein basis.
    # Shared periods cancel before bounding, even for nearly tied windows.
    def difference(product: np.ndarray) -> np.ndarray:
        windows = np.lib.stride_tricks.sliding_window_view(np.r_[product, product[: m - 1]], m)
        values = windows.mean(axis=1)
        return np.asarray(values - values[-m])

    upper = np.maximum(np.maximum(difference(u * u), difference(u * v)), difference(v * v))
    post_max = max(np.linalg.norm(u[-m:]), np.linalg.norm(v[-m:])) / np.sqrt(m)
    slack = 2 * post_max * (2 * error + 1e-10)
    return bool(np.mean(upper >= -slack) > alpha)


def _conformal(f: Fit, level: float) -> Result:
    """Invert cyclic RMSPE ranks for constant shifts (arXiv:1712.09089)."""
    keep = f.pre | f.post
    y = f.arrays.Y[f.target, keep]
    x = f.arrays.Y[f.donors][:, keep].T
    post = f.post[keep]
    # Keep rank, search and pruning tolerances in the same dimensionless units.
    distance = np.abs(y[:, None] - x)
    scale = float(distance[~post].max() or distance.max() or 1.0)
    y, x = y / scale, x / scale
    m = int(post.sum())
    att = f.mean(f.gap, f.post)
    minimum = 1 / len(y)

    alpha = 1 - level + 1e-14
    samples: dict[float, float] = {}

    def residual(theta: float) -> np.ndarray:
        adjusted = y - post * theta
        u = adjusted - x @ solve(x, adjusted).weights
        scores = _windows(u, m)
        samples[theta] = float(np.mean(scores >= scores[-m] - 1e-10))
        return u

    zero = residual(0.0)
    p = samples[0.0]
    if minimum > alpha:
        return Result(f, Interval(att, -np.inf, np.inf), p, minimum, {})
    delta = y[:, None] - x
    margin = np.max(np.abs(delta[~post])) + 1
    left, right = np.min(delta[post]) - margin, np.max(delta[post]) + margin

    def edge(a: float, b: float, u: np.ndarray, v: np.ndarray) -> float | None:
        if samples[a] > alpha:
            return a
        if not _possible(u, v, (a - b) * post, m, alpha):
            return None
        mid = 0.0 if min(a, b) < 0 < max(a, b) else (a + b) / 2
        if mid == a or mid == b or abs(a - b) < 1e-10:
            return b if samples[b] > alpha else None
        w = zero if mid == 0 else residual(mid)
        first = edge(a, mid, u, w)
        return first if first is not None else edge(mid, b, w, v)

    lo, hi = residual(left), residual(right)
    low = edge(left, right, lo, hi)
    high = edge(right, left, hi, lo)
    if low is None or high is None:
        raise NotIdentified(tr("sc.empty"))
    table = pd.DataFrame(sorted(samples.items()), columns=["theta", "p"])
    table["theta"] *= scale
    return Result(f, Interval(att, low * scale, high * scale), p, minimum, {"inversion": table})


def _ttest(f: Fit, level: float) -> Result:
    """Three consecutive holdouts, equations (5)-(8) of arXiv:1812.10820."""
    from scipy.stats import t

    m = int(f.post.sum())
    r = min(int(f.pre.sum()) // 3, m)
    if not r:
        raise NotIdentified(tr("sc.short"))
    idx = np.arange(len(f.pre))
    models = []
    effects = []
    for k in range(3):
        hold = (idx >= k * r) & (idx < (k + 1) * r)
        model = fit(f.arrays, f.target, f.donors, f.pre & ~hold, f.post, None)
        corrected = model.counterfactual + model.mean(model.gap, hold)
        models.append(replace(model, counterfactual=corrected))
        effects.append(models[-1].mean(models[-1].gap, f.post))
    avg = replace(
        f,
        weights=np.mean([z.weights for z in models], axis=0),
        counterfactual=np.mean([z.counterfactual for z in models], axis=0),
    )
    att = float(np.mean(effects))
    se = float(np.std(effects, ddof=1) * np.sqrt(1 / 3 + r / m))
    radius = se * t.ppf((1 + level) / 2, 2)
    p = float(2 * t.sf(abs(att) / se, 2)) if se else float(att == 0)
    return Result(
        avg,
        Interval(att, att - radius, att + radius),
        p,
        0.0,
        {"folds": pd.DataFrame({"att": effects})},
        se,
    )


def _split(f: Fit, level: float, bound: float) -> Result:
    """Affine gap prediction, arXiv:2610.32383 Remark 4 and Proposition 8."""
    from scipy.optimize import brentq
    from scipy.stats import chi2, norm, t

    n = int(f.pre.sum())
    if n < 5:
        raise NotIdentified(tr("sc.short"))
    idx = np.arange(len(f.pre))
    train = idx < n // 2
    valid = f.pre & ~train
    model = fit(f.arrays, f.target, f.donors, train, f.post, None)
    x = np.column_stack((np.ones(len(idx)), idx - idx[valid].mean()))
    beta = np.linalg.lstsq(x[valid], model.gap[valid], rcond=None)[0]
    corrected = replace(f, weights=model.weights, counterfactual=model.counterfactual + x @ beta)
    att = corrected.mean(corrected.gap, f.post)
    df = int(valid.sum()) - 2
    scale = np.sqrt(np.sum(corrected.gap[valid] ** 2) / df)
    leverage = 1 / valid.sum() + x[f.post, 1].mean() ** 2 / np.sum(x[valid, 1] ** 2)
    se = float(scale * np.sqrt(1 / f.post.sum() + leverage))

    def critical(alpha: float) -> float:
        if bound == 0:
            return float(t.isf(alpha / 2, df))
        return float(
            norm.isf(alpha / 4) * (1 + bound) / (1 - bound) * np.sqrt(df / chi2.ppf(alpha / 2, df))
        )

    radius = critical(1 - level) * se
    p = float(att == 0)
    if se:
        p = (
            1.0
            if abs(att) <= critical(1) * se
            else brentq(lambda a: critical(a) * se - abs(att) if a else np.inf, 0, 1)
        )
    table = pd.DataFrame(
        {"time": f.arrays.periods[f.pre], "training": train[f.pre], "gap": model.gap[f.pre]}
    )
    return Result(
        corrected, Interval(att, att - radius, att + radius), p, 0.0, {"split": table}, se
    )


def infer(f: Fit, mode: str, level: float, bound: float) -> Result:
    if mode == "placebo":
        return _space(f)
    if f.features is not None or np.ptp(f.arrays.weights[f.target, f.pre | f.post]):
        raise invalid_field("inference / match / weights")
    if mode == "placebo_time":
        return _time(f)
    if mode == "conformal":
        return _conformal(f, level)
    if mode == "ttest":
        return _ttest(f, level)
    if mode == "time_split" and 0 <= bound < 1:
        return _split(f, level, bound)
    raise invalid_field("inference / ar_bound")
