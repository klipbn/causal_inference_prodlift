from dataclasses import replace

import numpy as np

from ..core.contracts import Panel
from ..core.effect import Effect
from ..core.registry import method
from ..stats.simplex import solve
from ._adjust import estimate, history, optimize, tune
from ._fit import Float, prepare
from ._refit import refit

ASSUMPTIONS = ("sc.stability", "sc.support")


@method(
    id="synth.penalized",
    needs=Panel,
    inference="refit_placebo",
    estimands=("ATT",),
    designs=("single_event",),
    assumptions=(*ASSUMPTIONS, "refit_placebo"),
    references=("doi:10.1080/01621459.2021.1971535", "arXiv:1812.09970"),
    tier="validated",
    coverage=("test_synth_factors.py::test_shared_factors", "test_synth.py::test_refits"),
)
@refit
def penalized(
    panel: Panel, *, penalty: str | float = "cv", level: float = 0.95, seed: int = 0
) -> Effect:
    """Add penalty times weighted individual squared distances to SC loss.

    Requires stable interpolation and unaffected donors (Abadie and L'Hour).
    CV holds out each pre-period.

    Rank ATT against retuned donor placebos assuming exchangeable errors.

    Examples
    --------
    >>> import pandas as pd
    >>> df=pd.DataFrame(dict(i=[1,1,2,2],t=[1,2]*2,y=[1,3,1,1],g=[2,2,0,0]))
    >>> penalized(Panel(df,"i","t","y",cohort="g"),penalty=1).absolute.value
    2.0
    """
    f, _ = prepare(panel)
    x = history(f)
    v = tune(x, penalty, [0, 0.01, 0.1, 1, 10], train)
    w = train(x, v, f.weights)
    return estimate(
        panel,
        "synth.penalized",
        ASSUMPTIONS,
        [replace(f, weights=w, counterfactual=w @ f.arrays.Y[f.donors])],
        penalty=v,
    )


def train(x: Float, v: float, start: Float | None = None) -> Float:
    if start is None:
        start = solve(x.T, np.zeros(x.shape[1])).weights
    if v == 0:
        return start
    x = x / (np.abs(x).max() or 1)
    x = x / np.sqrt((1 + v) * x.shape[1])
    cost = v * np.sum(x * x, axis=1)

    def loss(w: Float) -> tuple[float, Float]:
        gap = w @ x
        return float(np.sum(gap**2) + np.sum(w * cost)), 2 * gap @ x.T + cost

    return optimize(start[None, :], loss).ravel()
