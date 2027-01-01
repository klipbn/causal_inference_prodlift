"""Exact subset averaging."""

from collections.abc import Callable, Mapping
from math import comb

from ..core.errors import DataProblem
from ..core.i18n import tr
from ..core.registry import method
from ._common import Contributions, result


@method(
    id="explain.shapley",
    needs=dict,
    kind="diagnostic",
    estimands=("change",),
    assumptions=("formula defined for all hybrids",),
    references=("doi:10.1007/s10888-011-9214-z",),
    tier="certified",
    golden=("formulas.shapley_product",),
    coverage=("test_explain.py::test_identity",),
)
def shapley(
    before: Mapping[str, float],
    after: Mapping[str, float],
    formula: Callable[[dict[str, float]], float],
) -> Contributions:
    """Average marginal changes over all replacement orders.

    Supply identical factor names and a deterministic scalar function
    defined on every hybrid mapping. Requires 2**n evaluations.

    Examples
    --------
    >>> shapley({"x":-1},{"x":2},lambda d:d["x"]**2).total
    3.0
    """
    if not before or set(before) != set(after):
        raise DataProblem(tr("explain.invalid"))
    names = list(before)
    n = len(names)
    values = [
        float(formula({k: (after if mask & (1 << i) else before)[k] for i, k in enumerate(names)}))
        for mask in range(1 << n)
    ]
    parts = [
        sum(
            (values[m | bit] - v) / (n * comb(n - 1, m.bit_count()))
            for m, v in enumerate(values)
            if not m & bit
        )
        for bit in (1 << i for i in range(n))
    ]
    return result(names, parts, values[-1] - values[0])
