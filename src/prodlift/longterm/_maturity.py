"""Numerical helpers for delayed outcomes."""

from fractions import Fraction
from itertools import accumulate
from math import fsum
from typing import Any

import numpy as np

_Array = np.ndarray[Any, Any]


def _curve(
    y: _Array, risk: _Array, n: _Array, sq: _Array | None, events: tuple[_Array, _Array] | None
) -> tuple[_Array, float, _Array, int | None, _Array]:
    pos, values = events if events is not None else (np.flatnonzero(y), y[y != 0])
    sums = np.asarray([fsum(column) for column in y.T])
    rate = sums / risk
    cumulative = np.cumsum(rate)
    total = float(cumulative[-1])
    # Bound errors before division by the potentially tiny net amount.
    # Mixed signs can also cancel within a single cohort's raw amount.
    mass = np.abs(values).sum() / risk.min()
    bound = (len(values) + len(risk) + 4) * np.finfo(float).eps * mass
    # Only aggregated inputs have irrecoverable summation error. Cauchy-Schwarz
    # bounds each cell's absolute mass even when refunds hide large amounts.
    error = np.zeros(len(risk))
    if events is None and sq is not None:
        error = np.finfo(float).eps * (np.sqrt(n[:, None] * sq).sum(axis=0) / risk)
        bound += error.sum()
    mixed = np.any(values < 0) and np.any(values > 0)
    if mixed or abs(total) <= bound or np.any(np.abs(cumulative - 0.95 * total) <= 2 * bound):
        return _exact_curve(y, risk, n, pos, values, error)
    share = cumulative / total
    days = int(np.flatnonzero(share >= 0.95)[0]) + 1
    return rate, total, share, days, y.sum(axis=1) / n


def _exact_curve(
    y: _Array, risk: _Array, n: _Array, pos: _Array, values: _Array, error: _Array
) -> tuple[_Array, float, _Array, int | None, _Array]:
    # Decimal input semantics, with exact division even for unequal risk sets.
    cells: dict[int, Fraction] = {}
    for index, value in zip(pos, values, strict=True):
        cells[index] = cells.get(index, Fraction()) + Fraction(str(float(value)))
    sums = [Fraction()] * len(risk)
    raw = [Fraction()] * len(n)
    for index, amount in cells.items():
        row, lag = divmod(int(index), len(risk))
        y[row, lag] = float(amount)
        sums[lag] += amount
        raw[row] += amount
    rates = [amount / int(size) for amount, size in zip(sums, risk, strict=True)]
    cumulative = list(accumulate(rates))
    total = cumulative[-1]
    share = np.full(len(risk), np.nan)
    days = None
    if abs(total) <= error.sum():
        total = Fraction()
    if total:
        ratios = [amount / total for amount in cumulative]
        share = np.asarray(ratios, dtype=float)
        # prefix - .95 * total = .05 * prefix - .95 * suffix.
        tolerance = 0.05 * error.cumsum() + 0.95 * (error.sum() - error.cumsum())
        for i, ratio in enumerate(ratios):
            gap = ratio - Fraction(19, 20)
            if gap >= 0 or abs(gap * total) <= tolerance[i]:
                days = i + 1
                break
    return (
        np.asarray(rates, dtype=float),
        float(total),
        share,
        days,
        np.asarray(raw, dtype=float) / n,
    )


def _variance(
    y: _Array,
    risk: _Array,
    n: _Array,
    center: _Array,
    sq: _Array | None,
    events: tuple[_Array, _Array] | None,
) -> float:
    # When each cell has the moments of one nonzero exposure, the same
    # centered representation also works directly on the moments.
    if (
        events is None
        and sq is not None
        and np.array_equal(sq, y**2)
        and (np.count_nonzero(y, axis=1) <= n).all()
    ):
        events = np.flatnonzero(y), y[y != 0]
    if events is not None:
        pos, values = events
        row, lag = np.divmod(pos, len(risk))
        observed = values / risk[lag]
        missing = n - np.bincount(row, minlength=len(n))
        # Identical complete observations have exactly zero dispersion.
        if not missing.any() and (observed == observed[0]).all() and (risk == risk[0]).all():
            return 0.0
        residual = observed - center[row]
        return float(np.sum(residual**2) + missing @ (center**2))

    assert sq is not None
    # One event per exposure makes the weighted second moments additive.
    # Center within each cohort before combining nonnegative contributions.
    eps = np.finfo(float).eps
    contributions = []
    for amounts, squares, size, fitted in zip(y, sq, n, center, strict=True):
        weighted = fsum(amounts / risk)
        second = fsum(squares / risk**2)
        offset = weighted**2 / size
        within = second - offset
        # Rounded cell totals can hide cancellation. Bound their absolute
        # mass by Cauchy-Schwarz before propagating error through W²/n.
        mass = fsum(np.sqrt(size * squares) / risk)
        mean = weighted / size
        error = eps * (second + 2 * mass * abs(mean) + offset)
        if within < -error:
            return float(within)
        if within > error:
            contributions.append(within)
        # Compare means in first-moment units so a small real difference
        # survives even when its square is below the second-moment error.
        gap = mean - fitted
        if abs(gap) > eps * (mass / size + abs(mean) + 2 * abs(fitted)):
            contributions.append(size * gap**2)
    return fsum(contributions)
