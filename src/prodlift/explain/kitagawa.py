"""Symmetric standardization of rates."""

import pandas as pd

from ..core.errors import DataProblem
from ..core.i18n import tr
from ..core.registry import method
from ._common import Contributions, Keys, indexed, keys, result


@method(
    id="explain.kitagawa",
    needs=pd.DataFrame,
    kind="diagnostic",
    estimands=("change",),
    assumptions=("comparable rates and nonnegative weights",),
    references=("doi:10.1080/01621459.1955.10501299",),
    tier="certified",
    golden=("formulas.kitagawa",),
    coverage=("test_explain.py::test_identity",),
)
def kitagawa(
    before: pd.DataFrame, after: pd.DataFrame, by: Keys, rate: str, weight: str
) -> Contributions:
    """Split a weighted mean change using Kitagawa (1955).

    Multiply rate differences by average shares and share differences by
    average rates. Normalize nonnegative weights separately. Carry the
    observed rate across an absent group so entry counts towards mix.

    Examples
    --------
    >>> a=pd.DataFrame(dict(g=[1],r=[1],w=[10]))
    >>> kitagawa(a,a.assign(r=2),"g","r","w").total
    1.0
    """
    a, b = [indexed(d, keys(by), [rate, weight]) for d in (before, after)]
    for d in (a, b):
        if (d[weight] < 0).any() or d[weight].sum() <= 0:
            raise DataProblem(tr("explain.weight"))
        d[weight] /= d[weight].sum()
    a, b = a.align(b, axis=0)
    x, y = a[weight].fillna(0), b[weight].fillna(0)
    u, v = a[rate].fillna(b[rate]), b[rate].fillna(a[rate])
    return result(
        ["rate", "mix"],
        [((v - u) * (x + y) / 2).sum(), ((y - x) * (u + v) / 2).sum()],
        (v * y - u * x).sum(),
        "component",
    )
