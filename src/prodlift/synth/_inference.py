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
    p = float(np.mean(ratios >= ratios[0] - 1e-9)) if len(table) > 1 else None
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


def _conformal(f: Fit, level: float) -> Result:
    """Invert cyclic RMSPE ranks for constant shifts (arXiv:1712.09089)."""
    keep = f.pre | f.post
    y = f.arrays.Y[f.target, keep]
    x = f.arrays.Y[f.donors][:, keep].T
    post = f.post[keep]
    m = int(post.sum())
    att = f.mean(f.gap, f.post)
    minimum = 1 / len(y)

    def test(theta: float) -> float:
        adjusted = y - post * theta
        u = adjusted - x @ solve(x, adjusted).weights
        windows = np.lib.stride_tricks.sliding_window_view(np.r_[u, u[: m - 1]], m)
        scores = np.sqrt(np.mean(windows**2, axis=1))
        return float(np.mean(scores >= scores[-m] - 1e-10))

    p = test(0)
    if minimum > 1 - level + 1e-14:
        return Result(f, Interval(att, -np.inf, np.inf), p, minimum, {})
    # Outside this bracket every post residual dominates every pre residual
    # for every convex combination, hence only the original shift wins.
    delta = y[:, None] - x
    margin = np.max(np.abs(delta[~post])) + 1
    left, right = np.min(delta[post]) - margin, np.max(delta[post]) + margin
    grid = np.unique(np.r_[np.linspace(left, right, 201), att, np.median(f.gap[f.post])])
    ps = np.array([test(z) for z in grid])
    accepted = np.flatnonzero(ps > 1 - level + 1e-14)
    if not len(accepted):
        raise NotIdentified(tr("sc.empty"))

    def edge(i: int, d: int) -> float:
        inside, outside = grid[i], grid[i + d]
        for _ in range(35):
            mid = (inside + outside) / 2
            if test(mid) > 1 - level + 1e-14:
                inside = mid
            else:
                outside = mid
        return float(inside)

    ci = Interval(att, edge(accepted[0], -1), edge(accepted[-1], 1))
    return Result(f, ci, p, minimum, {"inversion": pd.DataFrame({"theta": grid, "p": ps})})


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
