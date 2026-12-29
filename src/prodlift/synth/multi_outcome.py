from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from ..core.contracts import Panel
from ..core.effect import EffectTable
from ..core.errors import invalid_field
from ..core.registry import method
from ..stats.simplex import solve
from ._adjust import estimate, history
from ._fit import prepare
from ._refit import refit

ASSUMPTIONS = ("sc.stability", "sc.shared")


@method(
    id="synth.multi_outcome",
    needs=Panel,
    inference="refit_placebo",
    estimands=("ATT",),
    designs=("single_event",),
    assumptions=(*ASSUMPTIONS, "refit_placebo"),
    references=("arXiv:2311.16260", "arXiv:1812.09970"),
    tier="validated",
    coverage=("test_synth_factors.py::test_shared_factors", "test_synth.py::test_refits"),
)
@refit
def multi_outcome(panels: Sequence[Panel], *, level: float = 0.95, seed: int = 0) -> EffectTable:
    """Fit one simplex on stacked pre-period gaps (arXiv:2311.16260).

    Requires aligned panels with common latent factors and comparable scales.
    Returns marginal results in input order.

    Rank ATT against retuned donor placebos assuming exchangeable errors.

    Examples
    --------
    >>> import pandas as pd
    >>> df=pd.DataFrame(dict(i=[1,1,2,2],t=[1,2]*2,y=[1,3,1,1],g=[2,2,0,0]))
    >>> p=Panel(df,"i","t","y",cohort="g")
    >>> multi_outcome([p,p])[0].absolute.value
    2.0
    """
    if not panels:
        raise invalid_field("panels")
    fits = [prepare(p)[0] for p in panels]
    a = fits[0].arrays
    for f in fits[1:]:
        b = f.arrays
        if not all(
            np.array_equal(getattr(a, k), getattr(b, k))
            for k in ("units", "periods", "D", "launch")
        ):
            raise invalid_field("panels")
    x = np.hstack([history(f) for f in fits])
    w = solve(x.T, np.zeros(x.shape[1])).weights
    return EffectTable(
        estimate(
            p,
            "synth.multi_outcome",
            ASSUMPTIONS,
            [replace(f, weights=w, counterfactual=w @ f.arrays.Y[f.donors])],
        )
        for p, f in zip(panels, fits, strict=True)
    )
