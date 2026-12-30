"""Additive logarithmic mean Divisia index."""

from collections.abc import Mapping
from decimal import Context, Decimal, localcontext
from fractions import Fraction
from itertools import chain
from math import fsum, prod, ulp
from typing import Any, TypeAlias

import numpy as np
import pandas as pd

from ..core.errors import DataProblem
from ..core.i18n import tr
from ..core.registry import method
from ._common import Contributions, Keys, indexed, keys, result

Data: TypeAlias = pd.DataFrame | Mapping[str, float]


@method(
    id="explain.lmdi",
    needs=pd.DataFrame,
    kind="diagnostic",
    estimands=("change",),
    assumptions=("nonnegative products",),
    references=("doi:10.1016/j.enpol.2003.10.010",),
    tier="certified",
    golden=("formulas.lmdi.contributions",),
    coverage=("test_explain.py::test_identity",),
)
def lmdi(before: Data, after: Data, factors: Keys, by: Keys | None = None) -> Contributions:
    """Allocate a sum of nonnegative products by Ang (2005).

    Each log factor ratio is weighted by the logarithmic mean of products.
    Rows match by position or unique keys. Missing rows start or end at
    all zeros. Equal positive epsilon for each zero splits a transition
    equally among vanishing factors. Two zero products contribute nothing.

    Total is summed independently from the two sets of row products.
    The contribution column uses math.fsum for its default sum().
    When opposing contributions are large, their binary64 spacing can
    exceed the change. Their displayed sum may then differ from total.

    Examples
    --------
    >>> lmdi({"x":0},{"x":2},["x"]).total
    2.0
    """
    cols = keys(factors)
    groups = [] if by is None else keys(by)
    left, right = [
        indexed(pd.DataFrame([d]) if isinstance(d, Mapping) else d, groups, cols)
        for d in (before, after)
    ]
    if not groups and len(left) != len(right):
        raise DataProblem(tr("explain.unique"))
    a, b = [d.to_numpy(dtype=float) for d in left.align(right, axis=0, fill_value=0)]
    if (a < 0).any() or (b < 0).any():
        raise DataProblem(tr("explain.negative"))
    try:
        x, y = [_products(data) for data in (a, b)]
        if all(value == float(value) for value in chain(x, y)):
            total = fsum(chain(map(float, y), (-float(value) for value in x)))
        else:
            total = float(sum(y, Fraction()) - sum(x, Fraction()))
        values = _balance(_aggregate(a, b, x, y), total)
    except (OverflowError, ValueError) as exc:
        raise DataProblem(tr("explain.invalid")) from exc
    output = result(cols, values, total)
    return Contributions(_ContributionTable(output.table), total)


def _products(data: np.ndarray) -> list[Fraction]:
    # Even a one-unit product error can dominate the entire change.
    return [prod(map(Fraction.from_float, row.tolist()), start=Fraction(1)) for row in data]


def _decimal(value: Fraction) -> Decimal:
    return Decimal(value.numerator) / Decimal(value.denominator)


def _log_mean(before: Fraction, after: Fraction) -> Decimal:
    lo, hi = sorted((before, after))
    # The midpoint has quadratic relative error, below 64-digit precision
    # here. Dividing by log(hi / lo) would lose digits as the ratio approaches 1.
    if (hi - lo) * 10**32 <= lo:
        return _decimal((lo + hi) / 2)
    return _decimal(hi - lo) / _decimal(hi / lo).ln()


def _aggregate(
    a: np.ndarray, b: np.ndarray, x: list[Fraction], y: list[Fraction]
) -> list[Fraction]:
    """Round each factor only after cancellation across rows."""
    totals = [Fraction() for _ in a.T]
    with localcontext(Context(prec=64)):
        for left, right, before, after in zip(a, b, x, y, strict=True):
            if not before or not after:
                if before == after:
                    continue
                zeros = np.flatnonzero((left == 0) | (right == 0))
                for index in zeros:
                    totals[index] += (after - before) / len(zeros)
                continue
            logs = [
                Decimal.from_float(float(v)).ln() - Decimal.from_float(float(u)).ln()
                if u != v
                else Decimal(0)
                for u, v in zip(left, right, strict=True)
            ]
            if not any(logs):
                continue
            delta = after - before
            mean = _log_mean(before, after)
            row = [Fraction(mean * log) for log in logs]
            residual = delta - sum(row, Fraction())
            largest = max(map(abs, row))
            tied = [i for i, value in enumerate(row) if abs(value) == largest]
            for i in tied:
                row[i] += residual / len(tied)
            for i, value in enumerate(row):
                totals[i] += value
    return totals


def _balance(exact: list[Fraction], total: float) -> list[float]:
    """Choose the smallest rounding adjustment that improves the accurate sum."""
    values = list(map(float, exact))
    error = abs(total - fsum(values))
    if not error:
        return values
    # Include the target in the expansion to avoid rounding the sum twice.
    residual = fsum(chain([total], (-v for v in values)))
    best = (error, 0.0)
    adjusted = values
    # A rounding residual from a large term must never become a real
    # contribution of a small factor. Move ties together, preserving at least half the significand.
    for amount in sorted(set(exact), key=abs, reverse=True):
        original = float(amount)
        if original == amount:
            continue
        group = [i for i, value in enumerate(exact) if value == amount]
        candidate = values.copy()
        rounded = original + residual / len(group)
        distance = abs(rounded - original) / ulp(original)
        if abs(rounded - original) > np.sqrt(np.finfo(float).eps) * abs(original):
            continue
        for i in group:
            candidate[i] = rounded
        score = (abs(total - fsum(candidate)), distance)
        if score < best:
            best, adjusted = score, candidate
    return adjusted


class _ContributionSeries(pd.Series):  # type: ignore[misc]
    """Sum binary64 contributions independently of factor order."""

    def sum(self, *args: Any, **kwargs: Any) -> Any:
        if not args and not kwargs and self.dtype == np.float64 and np.isfinite(self).all():
            return fsum(self)
        return super().sum(*args, **kwargs)


class _ContributionTable(pd.DataFrame):  # type: ignore[misc]
    @property
    def _constructor_sliced(self) -> type[pd.Series]:
        return _ContributionSeries
