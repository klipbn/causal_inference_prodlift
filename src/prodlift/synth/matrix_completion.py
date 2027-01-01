"""Nuclear-norm matrix completion with unpenalized additive effects."""

import numpy as np

from ..core.contracts import Panel
from ..core.effect import Effect
from ..core.registry import method
from ._fit import Float, Mask
from ._low_rank import ASSUMPTIONS, COVERAGE, result, sample
from ._refit import refit


def common_path(y: Float, mask: Mask) -> Float | None:
    """Solve exactly when unpenalized period effects alone give zero loss."""
    path = y[mask.argmax(0), np.arange(y.shape[1])]
    return path if np.all(~mask | (y == path)) else None


def complete(y: Float, w: Float, penalty: float) -> Float:
    """Alternate weighted intercepts and a proximal nuclear-norm step (max w <= 1)."""
    path = common_path(y, w > 0)
    if path is not None:
        return np.broadcast_to(path, y.shape)
    # Anchor each free row intercept at a training cell, including in CV folds.
    offset = y[np.arange(len(y)), w.argmax(1), None]
    y = y - offset
    rows = w.sum(1, keepdims=True)
    cols = w.sum(0)
    b = np.zeros(y.shape[1])
    # Initialize the unpenalized part first. Otherwise a nearly zero
    # penalty can freeze row and column offsets in the low-rank term.
    for _ in range(250):
        a = (w * (y - b)).sum(1, keepdims=True) / rows
        new_b = (w * (y - a)).sum(0) / cols
        if np.linalg.norm(new_b - b) <= 1e-10 * np.linalg.norm(new_b):
            break
        b = new_b
    if np.isinf(penalty):
        return np.asarray(offset + (a + new_b), dtype=np.float64)
    low = np.zeros_like(y)
    fit = low
    tol = 1e-6 * np.linalg.norm(w * y)
    for _ in range(250):
        a = (w * (y - low - b)).sum(1, keepdims=True) / rows
        b = (w * (y - low - a)).sum(0) / cols
        u, d, v = np.linalg.svd(low + w * (y - low - a - b), full_matrices=False)
        low = (u * np.maximum(d - penalty, 0)) @ v
        new = a + b + low
        if np.linalg.norm(new - fit) <= tol:
            return np.asarray(offset + new, dtype=np.float64)
        fit = new
    return offset + fit


def select(y: Float, mask: Mask, seed: int) -> float:
    base = complete(y, mask.astype(float), np.inf)
    scale = np.linalg.norm(mask * (y - base), ord=2)
    if scale == 0:
        return 0.0
    grid = scale * np.geomspace(1, 0.05, 9)
    rng = np.random.default_rng(seed)
    losses = np.zeros(len(grid))
    for _ in range(5):
        hold = (rng.random(y.shape) < 0.2) & mask
        hold[~(mask & ~hold).any(1)] = False
        hold[:, ~(mask & ~hold).any(0)] = False
        w = (mask & ~hold).astype(float)
        for k, lam in enumerate(grid):
            pred = complete(y, w, lam)
            losses[k] += np.sum((pred[hold] - y[hold]) ** 2)
    return float(grid[np.argmin(losses)])


@method(
    id="synth.matrix_completion",
    needs=Panel,
    inference="refit_placebo",
    estimands=("ATT",),
    designs=("single_event", "staged"),
    assumptions=(*ASSUMPTIONS, "refit_placebo"),
    references=("arXiv:1710.10251", "arXiv:1812.09970"),
    tier="validated",
    coverage=(*COVERAGE, "test_synth.py::test_refits"),
    golden=("synth.published_sdid_paper_table1.MC",),
)
@refit
def matrix_completion(panel: Panel, *, level: float = 0.95, seed: int = 0) -> Effect:
    """Fit additive effects plus a low-rank matrix on untreated cells.

    Minimize half squared error plus lambda times the nuclear norm.
    Five random validation splits select lambda under stable latent structure.
    Panel weights apply to aggregation of treated cells only.

    Rank ATT against retuned donor placebos assuming exchangeable errors.

    Examples
    --------
    >>> import pandas as pd
    >>> df=pd.DataFrame(dict(i=[1,1,2,2],t=[1,2]*2,y=[1,3,1,1],g=[2,2,0,0]))
    >>> round(matrix_completion(Panel(df,"i","t","y",cohort="g")).absolute.value,4)
    2.0
    """
    s = sample(panel, level, True)
    y = np.where(s.train, s.a.Y, 0.0)
    lam = select(y, s.train, seed)
    pred = complete(y, s.train.astype(float), lam)
    return result(
        "synth.matrix_completion", s, pred, level, {"lambda": lam, "outcome": panel.outcome}
    )
