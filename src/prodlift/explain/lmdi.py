"""Additive logarithmic mean Divisia index."""

from collections.abc import Mapping
from itertools import chain
from math import fsum
from typing import TypeAlias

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
    x, y = a.prod(axis=1), b.prod(axis=1)
    delta = y - x
    zero = (a == 0) | (b == 0)
    regular = ~zero.any(axis=1)
    parts = zero * (delta / np.maximum(1, zero.sum(axis=1)))[:, None]
    u, v = x[regular], y[regular]
    if (u == 0).any() or (v == 0).any():
        raise DataProblem(tr("explain.invalid"))
    mean = np.divide(v - u, _log_ratio(u, v), out=u.copy(), where=v != u)
    parts[regular] = mean[:, None] * _log_ratio(a[regular], b[regular])
    try:
        total = fsum(chain(y, -x))
        values = _aggregate(parts, x, y)
    except (OverflowError, ValueError) as exc:
        raise DataProblem(tr("explain.invalid")) from exc
    _balance(values, total)
    return result(cols, values.tolist(), total)


def _aggregate(parts: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Keep low bits of each row change until the final factor sum."""
    corrections: list[list[float]] = [[] for _ in parts.T]
    for row, before, after in zip(parts, x, y, strict=True):
        # Subtract the allocations directly from both products. Rounding
        # after - before first would lose small terms even with fsum later.
        residual = fsum((after, -before, *(-row)))
        if residual:
            # Minimize relative perturbation and preserve equal allocations.
            magnitude = np.abs(row)
            largest = magnitude.max()
            if largest:
                tied = np.flatnonzero(magnitude == largest)
                for index in tied:
                    corrections[index].append(residual / len(tied))
    return np.array([fsum(chain(col, corrections[i])) for i, col in enumerate(parts.T)])


def _balance(values: np.ndarray, total: float) -> None:
    """Reduce rounding error in the displayed sum without changing the target."""
    residual = total - values.sum()
    if residual == 0:
        return
    # Prefer the smallest relative adjustment. Cancellation can make the
    # target unreachable in binary64, so keep only strict improvements.
    for i in np.argsort(-np.abs(values)):
        original = values[i]
        if original == 0:
            break
        values[i] = original + residual
        remaining = total - values.sum()
        if remaining == 0:
            return
        if abs(remaining) < abs(residual):
            residual = remaining
        else:
            values[i] = original


def _log_ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    # Use the same magnitude in both directions, including near equality.
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    with np.errstate(over="ignore"):
        ratio = (hi - lo) / lo
    magnitude: np.ndarray = np.log1p(ratio)
    extreme = np.isinf(ratio)
    magnitude[extreme] = np.log(hi[extreme]) - np.log(lo[extreme])
    np.copysign(magnitude, b - a, out=magnitude)
    return magnitude
