from dataclasses import replace

import numpy as np

from ..core.contracts import Panel
from ..core.effect import Effect
from ..core.registry import method
from ..stats.simplex import solve
from ._adjust import estimate, history, tune
from ._fit import Float, prepare
from ._refit import refit

ASSUMPTIONS = ("sc.stability", "sc.linear")


@method(
    id="synth.augmented",
    needs=Panel,
    inference="refit_placebo",
    estimands=("ATT",),
    designs=("single_event",),
    assumptions=(*ASSUMPTIONS, "refit_placebo"),
    references=("arXiv:1811.04170", "arXiv:1812.09970"),
    tier="validated",
    coverage=("test_synth_factors.py::test_shared_factors", "test_synth.py::test_refits"),
)
@refit
def augmented(
    panel: Panel, *, ridge: str | float = "cv", level: float = 0.95, seed: int = 0
) -> Effect:
    """Correct convex weights by centered ridge regression (arXiv:1811.04170).

    Assumes stable linear extrapolation. CV holds out each pre-period.
    Weights may be negative.

    Rank ATT against retuned donor placebos assuming exchangeable errors.

    Examples
    --------
    >>> import pandas as pd
    >>> df=pd.DataFrame(dict(i=[1,1,2,2],t=[1,2]*2,y=[1,3,1,1],g=[2,2,0,0]))
    >>> augmented(Panel(df,"i","t","y",cohort="g"),ridge=1).absolute.value
    2.0
    """
    f, _ = prepare(panel)
    w, v = correct(history(f), f.weights, ridge)
    result = replace(f, weights=w, counterfactual=w @ f.arrays.Y[f.donors])
    return estimate(panel, "synth.augmented", ASSUMPTIONS, [result], ridge=v)


def adjust(x: Float, w: Float, v: float) -> Float:
    z = x - x.mean(0)
    u, s, vt = np.linalg.svd(z, full_matrices=False)
    gain = (
        s / (s * s + v)
        if v
        else np.divide(
            1.0, s, out=np.zeros_like(s), where=s > s[0] * max(z.shape) * np.finfo(float).eps
        )
    )
    delta = u @ (gain * (vt @ (w @ x)))
    return w - (delta - delta.mean())


def correct(x: Float, w: Float, ridge: str | float) -> tuple[Float, float]:
    scale = float(np.sum((x - x.mean(0)) ** 2)) or 1.0

    def train(z: Float, v: float) -> Float:
        return adjust(z, solve(z.T, np.zeros(z.shape[1])).weights, v)

    v = tune(x, ridge, [scale * b for b in (0.0001, 0.001, 0.01, 0.1, 1, 100)], train)
    return adjust(x, w, v), v
