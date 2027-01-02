"""Two independent randomized assignments."""

from collections.abc import Hashable

import numpy as np

from ..core.contracts import Trial
from ..core.effect import Effect
from ..core.registry import method
from ._common import ASSUMPTIONS, check_size, skew_check
from ._randomized import binary, result, units


@method(
    id="experiment.interaction",
    needs=Trial,
    designs=("random",),
    estimands=("interaction",),
    assumptions=(*ASSUMPTIONS, "independent_assignments"),
    references=(
        "arXiv:1211.2481",
        "doi:10.1016/0304-4076(85)90158-7",
    ),
    tier="validated",
    coverage=("test_factorial.py::test_randomized",),
    inference="HC2",
)
def interaction(
    trial: Trial,
    *,
    metric: str,
    other: str,
    variant: Hashable | None = None,
    level: float = 0.95,
    seed: int = 0,
) -> Effect:
    """Estimate the product coefficient in a saturated 2 x 2 regression.

    For independent assignments and units, subtract the effect at other=0
    from that at other=1. HC2 variance sums the four cell mean variances.

    Examples
    --------
    >>> import pandas as pd
    >>> from prodlift import Mean
    >>> df=pd.DataFrame(dict(z=[0]*4+[1]*4,b=[0,0,1,1]*2,y=[0,2,2,4,3,5,9,11]))
    >>> interaction(Trial(df,"z",0,(Mean("m","y"),)),metric="m",other="b").absolute.value
    4.0
    """
    rows, z, y = units(trial, metric, variant, level)
    b = binary(rows, other)
    cells = [y[(z == i) & (b == j)] for i in range(2) for j in range(2)]
    for cell in cells:
        check_size(len(cell))
    signs = (1.0, -1.0, -1.0, 1.0)
    value = float(np.dot(signs, [c.mean() for c in cells]))
    se = float(np.sqrt(sum(c.var(ddof=1) / len(c) for c in cells)))
    checks = skew_check(list(zip(signs, cells, strict=True)))
    return result(trial, "interaction", metric, level, len(y), value, se, len(y) - 4, checks)
