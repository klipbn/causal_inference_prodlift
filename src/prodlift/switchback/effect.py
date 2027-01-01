"""Stable exposure contrasts on randomized market schedules."""

import numpy as np
import pandas as pd
from scipy.stats import t

from ..core._panel import Float, PanelArrays
from ..core.contracts import Panel
from ..core.effect import Effect, Interval, decide_claim
from ..core.errors import DataProblem, NotIdentified
from ..core.i18n import tr
from ..core.registry import method as register

_ASSUMPTIONS = ("random_assignment", "no_anticipation", "bounded carryover", "independent markets")


def _markets(a: PanelArrays, starts: tuple[int, ...], balanced: bool) -> tuple[Float, Float, Float]:
    codes, labels = pd.factorize(a.clusters)
    if not np.isfinite(a.Y).all() or not (a.weights > 0).all():
        raise DataProblem(tr("switchback.input"))
    mass = np.zeros((len(labels), len(a.periods)))
    y = np.zeros_like(mass)
    d = np.zeros_like(mass)
    np.add.at(mass, codes, a.weights)
    np.add.at(y, codes, a.Y * a.weights)
    d[codes] = a.D
    blocks = d[:, starts]
    counts = blocks.sum(1)
    if (
        not np.array_equal(d[codes], a.D)
        or not np.array_equal(np.repeat(blocks, np.diff((*starts, len(a.periods))), axis=1), d)
        or (balanced and (abs(2 * counts - len(starts)) > 1).any())
    ):
        raise DataProblem(tr("switchback.input"))
    return y / mass, d, mass


def _adjust(
    y: Float, d: Float, stable: Float, a: PanelArrays, starts: tuple[int, ...], m: int
) -> Float:
    """Fit ridge lag forecasts and shrunk hour means outside each time fold."""
    time = np.arange(y.shape[1])
    if pd.api.types.is_datetime64_any_dtype(a.periods):
        dates = pd.DatetimeIndex(a.periods)
        hour = np.asarray(dates.dayofweek * 24 + dates.hour)
    else:
        hour = time % 168
    block = np.searchsorted(starts, time, side="right") - 1
    # Lags must precede every coin determining the current exposure.
    end = np.asarray(starts)[block[np.maximum(0, time - m)]]
    result = y.copy()
    for fold in np.array_split(np.arange(len(starts)), min(5, len(starts))):
        test = np.isin(block, fold)
        train = (time < np.flatnonzero(test)[0] - m) | (end > np.flatnonzero(test)[-1] + m + 2)
        for i, row in enumerate(y):
            use = train & stable[i].astype(bool)
            if use.sum() < 8:
                continue
            base = row.copy()
            for arm in (0, 1):
                mask = d[i] == arm
                if (mask & use).any():
                    base[mask] -= row[mask & use].mean()
            x = np.column_stack(
                [np.where(end >= lag, base[np.maximum(end - lag, 0)], 0.0) for lag in (1, 2)]
            )
            z = x[use]
            penalty = np.sum(z * z) / len(z) ** 0.5 + 1e-10
            beta = np.linalg.solve(z.T @ z + np.eye(2) * penalty, z.T @ base[use])
            seasonal = np.bincount(hour[use], base[use], minlength=168) / (
                5 + np.bincount(hour[use], minlength=168)
            )
            result[i, test] -= x[test] @ beta + seasonal[hour[test]]
    return result


def _contrast(
    d: Float, w: Float, m: int, starts: tuple[int, ...], balanced: bool, ht: bool
) -> tuple[Float, Float]:
    time = np.arange(d.shape[-1])
    last = np.maximum.accumulate(
        np.where(np.diff(d, axis=-1, prepend=d[..., :1]), time, 0), axis=-1
    )
    valid = (time - last >= m) * w
    if ht:
        index = np.searchsorted(starts, time, side="right")
        span = index - index[np.maximum(time - m, 0)] + 1
        k = len(starts)
        # Marginalize the random extra arm for odd balanced schedules.
        if balanced:
            probabilities = []
            for count in (k // 2, (k + 1) // 2):
                r = np.arange(int(span.max()))
                probabilities.append(np.cumprod(np.maximum(count - r, 0) / (k - r)))
            prob = np.mean(probabilities, axis=0)[span - 1]
        else:
            prob = 0.5**span
        if (prob[m:] == 0).any():
            raise NotIdentified(tr("switchback.contrast"))
        return valid * (2 * d - 1) / prob / w[:, m:].sum(), valid
    treated = (valid * d).sum(axis=(-1, -2), keepdims=True)
    control = (valid * (1 - d)).sum(axis=(-1, -2), keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return valid * (d / treated - (1 - d) / control), valid


def _permutation(
    y: Float,
    d: Float,
    w: Float,
    m: int,
    starts: tuple[int, ...],
    balanced: bool,
    ht: bool,
    value: float,
    draws: int,
    seed: int,
    level: float,
) -> tuple[float, float, float, float]:
    rng = np.random.default_rng(seed)
    lengths = np.diff((*starts, d.shape[1]))
    # Plug-in sharp alternative: an active period persists for m periods.
    active = (
        np.maximum.accumulate(np.where(d, np.arange(d.shape[1]), -m - 1), axis=1)
        >= np.arange(d.shape[1]) - m
    )
    baseline = y - value * active
    samples = []
    slopes = []
    null = []
    batch = max(1, 200000 // d.size)
    for offset in range(0, draws, batch):
        size = min(batch, draws - offset)
        if balanced:
            coins = rng.permuted(np.broadcast_to(d[:, starts], (size, len(d), len(starts))), axis=2)
        else:
            coins = (rng.random((size, len(d), len(starts))) < 0.5).astype(float)
        path = np.repeat(coins, lengths, axis=2)
        weights, _ = _contrast(path, w, m, starts, balanced, ht)
        samples.append((weights * (baseline + value * path)).sum((1, 2)) - value)
        slopes.append((weights * (path - active)).sum((1, 2)) - 1)
        null.append((weights * y).sum((1, 2)))
    errors = np.concatenate(samples)
    ok = np.isfinite(errors)
    if not ok.any():
        raise NotIdentified(tr("switchback.contrast"))
    p = (1 + (abs(np.concatenate(null)[ok]) >= abs(value)).sum()) / (1 + ok.sum())
    # Invert |observed - tau| <= |permuted(tau) - tau| draw by draw.
    # Draws with non-contracting slopes need not give bounded limits.
    slope = np.concatenate(slopes)[ok]
    error = errors[ok]
    rank = int(np.ceil((len(error) + 1) * level)) - 1
    if np.sum(abs(slope) < 1 - 1e-12) <= rank:
        half = float(np.quantile(abs(error), level, method="higher"))
        return float(error.std()), value - half, value + half, float(p)
    bounds = []
    for sign in (-1, 1):
        denom = 1 - sign * slope * np.sign(error)
        radii = np.divide(
            abs(error), denom, out=np.full_like(error, np.inf), where=abs(slope) < 1 - 1e-12
        )
        bounds.append(value + sign * float(np.partition(radii, rank)[rank]))
    return float(error.std()), bounds[0], bounds[1], float(p)


def _hac(
    scores: Float, starts: tuple[int, ...], m: int, level: float, value: float
) -> tuple[float, float, float]:
    s = np.add.reduceat(scores, starts, axis=1)
    n = s.size
    lags = min(
        len(starts) - 1,
        max(int(4 * (len(starts) / 100) ** (2 / 9)), int(np.ceil(m / min(np.diff(starts))))),
    )
    variance = np.sum(s * s)
    for lag in range(1, lags + 1):
        variance += 2 * (1 - lag / (lags + 1)) * np.sum(s[:, lag:] * s[:, :-lag])
    se = float(np.sqrt(max(0, variance) * n / (n - 2)))
    return (
        se,
        float(t.ppf((1 + level) / 2, n - 2) * se),
        float(2 * t.sf(abs(value) / se, n - 2)) if se else float(value == 0),
    )


def _scores(
    y: Float,
    d: Float,
    w: Float,
    valid: Float,
    coef: Float,
    value: float,
    m: int,
    starts: tuple[int, ...],
    balanced: bool,
    ht: bool,
) -> Float:
    n = y.shape[1]
    if ht:
        scores: Float = coef * y - value * w * (np.arange(n) >= m) / w[:, m:].sum()
        if balanced:
            # Conditioning on arm counts removes the linear coin-total
            # component. A joint exposure contributes once per coin.
            b = np.searchsorted(starts, np.arange(n), side="right")
            span = b[m:] - b[: n - m] + 1
            for i, row in enumerate(d):
                means = sum(
                    np.average(y[i], weights=valid[i] * (row == arm))
                    for arm in (0, 1)
                    if np.any(valid[i] * (row == arm))
                )
                slope = means * np.sum(w[i, m:] * span) / w[:, m:].sum() / len(starts)
                scores[i, list(starts)] -= slope * (2 * row[list(starts)] - 1)
    else:
        scores = coef * (y - value * d - (valid * (y - value * d)).sum() / valid.sum())
    return scores


def _validate(
    method: str, assignment: str, level: float, draws: int, m: int, starts: tuple[int, ...], n: int
) -> None:
    if (
        method not in ("auto", "regression", "ht")
        or assignment not in ("random", "balanced")
        or not 0 < level < 1
        or not isinstance(draws, int)
        or draws < 2
        or any(isinstance(j, bool) or not isinstance(j, (int, np.integer)) for j in (m, *starts))
        or not 0 <= m < n
        or len(starts) < 2
        or starts[0] != 0
        or min(np.diff((*starts, n))) <= 0
    ):
        raise DataProblem(tr("switchback.input"))


def _estimate(
    a: PanelArrays,
    m: int,
    starts: tuple[int, ...],
    balanced: bool,
    ht: bool,
    covariates: bool,
    draws: int,
    seed: int,
    level: float,
) -> tuple[Interval, float, float, int]:
    y, d, w = _markets(a, starts, balanced)
    coef, valid = _contrast(d, w, m, starts, balanced, ht)
    if not np.isfinite(coef).all() or not (coef > 0).any() or not (coef < 0).any():
        raise NotIdentified(tr("switchback.contrast"))
    blocks = len(starts) * len(d)
    if covariates:
        # Under the sharp null forecasts must be invariant to permutations.
        if blocks < 30:
            y = _adjust(y, np.zeros_like(d), w, a, starts, m)
        else:
            y = _adjust(y, d, valid, a, starts, m)
    value = float((coef * y).sum())
    if blocks < 30:
        se, low, high, p = _permutation(y, d, w, m, starts, balanced, ht, value, draws, seed, level)
    else:
        scores = _scores(y, d, w, valid, coef, value, m, starts, balanced, ht)
        se, half, p = _hac(scores, starts, m, level, value)
        low, high = value - half, value + half
    return Interval(value, low, high), se, p, blocks


@register(
    id="switchback.effect",
    needs=Panel,
    estimands=("ATE",),
    designs=("random",),
    assumptions=_ASSUMPTIONS,
    references=("arXiv:2009.00148", "arXiv:2209.00197", "arXiv:2510.22864", "arXiv:2608.24038"),
    tier="validated",
    inference="HAC or permutation",
    coverage=("test_switchback.py::test_switchback_effect",),
)
def effect(
    panel: Panel,
    carryover: int = 0,
    method: str = "auto",
    *,
    covariates: bool = True,
    starts: tuple[int, ...] | None = None,
    assignment: str = "random",
    level: float = 0.95,
    draws: int = 1999,
    seed: int = 0,
) -> Effect:
    """Estimate the all-on minus all-off contrast under bounded persistence.

    Pass design.starts and design.assignment for blocked schedules. Otherwise
    each period is an independent fair coin. Regression (auto) subtracts
    cross-fitted pre-block lag and hour-of-week forecasts (hourly grid),
    then compares weighted means after washout. HT divides stable outcomes
    by their joint exposure probability and total eligible mass.
    Bartlett HAC uses market-block scores. Below 30 blocks, Monte Carlo
    intervals assume additive persistence through the last active lag,
    holding fitted forecasts fixed. If inversion is unbounded, use the
    plug-in permutation error quantile. Balanced draws condition on arm totals.

    Examples
    --------
    >>> from prodlift import sim
    >>> effect(sim.panel(40,40,switchback=True).data, covariates=False).estimand
    'ATE'
    """
    a = panel.arrays()
    n = len(a.periods)
    m = carryover
    starts = tuple(range(n)) if starts is None else tuple(starts)
    _validate(method, assignment, level, draws, m, starts, n)
    balanced = assignment == "balanced"
    ht = method == "ht"
    interval, se, p, blocks = _estimate(a, m, starts, balanced, ht, covariates, draws, seed, level)
    name = "switchback.effect"
    checks = panel.issues()
    return Effect(
        name,
        panel.outcome,
        "ATE",
        interval,
        se=se,
        p_value=p,
        inference="permutation" if blocks < 30 else "HAC",
        level=level,
        checks=checks,
        n={"blocks": blocks, "periods": n, "units": len(a.units)},
        claim=decide_claim(name, "random", checks),
        assumptions=_ASSUMPTIONS,
        meta={"fingerprint": panel.fingerprint(), "assignment": "random"},
    )
