"""Triply robust panel imputation."""

from itertools import product

import numpy as np

from ..core.contracts import Panel
from ..core.effect import Effect
from ..core.errors import NotIdentified
from ..core.i18n import tr
from ..core.registry import method
from ._fit import Float, Mask
from ._low_rank import ASSUMPTIONS, COVERAGE, result, sample
from ._refit import refit
from .matrix_completion import common_path, complete


def predict(y: Float, mask: Mask, i: int, t: int, params: tuple[float, float, float]) -> float:
    time, unit, penalty = params
    common = mask & mask[i]
    distance = np.sqrt(((y - y[i]) ** 2 * common).sum(1) / common.sum(1))
    lag = np.abs(np.arange(y.shape[1]) - t)
    w = mask * np.exp(-unit * distance[:, None] - time * lag)
    return float(complete(y, w, penalty)[i, t])


@method(
    id="synth.trop",
    needs=Panel,
    inference="refit_placebo",
    estimands=("ATT",),
    designs=("single_event", "staged"),
    assumptions=(*ASSUMPTIONS, "refit_placebo"),
    references=("arXiv:2508.21536", "arXiv:1812.09970"),
    coverage=(*COVERAGE, "test_synth.py::test_refits"),
    tier="experimental",
)
@refit
def trop(panel: Panel, *, level: float = 0.95, seed: int = 0) -> Effect:
    """Fit exponentially weighted matrix completion per treated cell.

    Experimental approximation to arXiv:2508.21536. Tune time decay,
    unit RMS distance decay and nuclear penalty by holding out up to
    three target history cells individually. Assume stable latent factors
    and representative validation periods.

    Rank ATT against retuned donor placebos assuming exchangeable errors.

    Examples
    --------
    >>> import pandas as pd
    >>> df=pd.DataFrame(dict(i=[1]*4+[2]*4,t=[1,2,3,4]*2,y=[1,1,1,3,1,1,1,1],g=[4]*4+[0]*4))
    >>> round(trop(Panel(df,"i","t","y",cohort="g")).absolute.value,4)
    2.0
    """
    s = sample(panel, level)
    if np.min(s.train.sum(1)) < 2:
        raise NotIdentified(tr("sc.short"))
    mean = s.a.Y[s.train].mean()
    scale = s.a.Y[s.train].std() or 1.0
    y = np.where(s.train, (s.a.Y - mean) / scale, 0.0)
    rng = np.random.default_rng(seed)
    cells = np.argwhere(s.train & s.targets[:, None])
    grid = list(
        product((0.0, 2 / y.shape[1]), (0.0, 0.5), np.sqrt(max(y.shape)) * np.array([0.5, 2.0]))
    )
    losses = np.zeros(len(grid))
    for i, t in cells[rng.choice(len(cells), min(3, len(cells)), replace=False)]:
        mask = s.train.copy()
        mask[i, t] = False
        for k, params in enumerate(grid):
            losses[k] += (predict(y, mask, i, t, params) - y[i, t]) ** 2
    best = grid[np.argmin(losses)]
    pred = np.zeros_like(y)
    # Preserve exact period effects through the inverse standardization.
    path = common_path(s.a.Y, s.train)
    for i, t in np.argwhere(s.post):
        pred[i, t] = path[t] if path is not None else mean + scale * predict(y, s.train, i, t, best)
    return result(
        "synth.trop",
        s,
        pred,
        level,
        {
            "time_decay": best[0],
            "unit_decay": best[1],
            "penalty": best[2],
            "outcome": panel.outcome,
        },
    )
