"""Additive logarithmic mean Divisia index."""

from collections.abc import Mapping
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
    return result(cols, parts.sum(axis=0).tolist(), delta.sum())


def _log_ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    close = np.abs(b - a) < a * 0.5
    out = np.log(b) - np.log(a)
    out[close] = np.log1p((b[close] - a[close]) / a[close])
    return out
