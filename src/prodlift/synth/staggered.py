from dataclasses import replace

import numpy as np

from ..core.contracts import Panel
from ..core.effect import Effect
from ..core.errors import NotIdentified, invalid_field
from ..core.i18n import tr
from ..core.registry import method
from ..stats.simplex import solve
from ._adjust import estimate, history, optimize, tune
from ._fit import Fit, Float, fit
from ._refit import refit
from .augmented import correct

ASSUMPTIONS = ("sc.stability", "sc.linear")


@method(
    id="synth.staggered",
    needs=Panel,
    inference="refit_placebo",
    estimands=("ATT",),
    designs=("staged",),
    assumptions=(*ASSUMPTIONS, "refit_placebo"),
    references=("arXiv:1912.03290", "arXiv:1812.09970"),
    tier="validated",
    coverage=("test_synth_factors.py::test_shared_factors", "test_synth.py::test_refits"),
)
@refit
def staggered(
    panel: Panel, *, pooling: str | float = "cv", level: float = 0.95, seed: int = 0
) -> Effect:
    """Blend separate and pooled event-time losses (arXiv:1912.03290).

    Use common pre-lags and never-treated donors under stable linear
    extrapolation. CV holds out a lag across cohorts. Ridge-correct each
    cohort and average full post cells by target weight.

    Rank ATT against retuned donor placebos assuming exchangeable errors.

    Examples
    --------
    >>> import pandas as pd
    >>> df=pd.DataFrame(dict(i=[1]*3+[2]*3,t=[1,2,3]*2,y=[1,1,3,1,1,1],g=[3]*3+[0]*3))
    >>> staggered(Panel(df,"i","t","y",cohort="g")).absolute.value
    2.0
    """
    if pooling != "cv" and (not isinstance(pooling, (int, float)) or not 0 <= pooling <= 1):
        raise invalid_field("pooling")
    a = panel.arrays()
    donors = np.flatnonzero(~a.D.any(1))
    targets = np.flatnonzero(a.D.any(1))
    if (
        not donors.size
        or not targets.size
        or not np.isfinite(a.Y).all()
        or not np.isfinite(a.D).all()
        or (np.diff(a.D, axis=1) < 0).any()
    ):
        raise NotIdentified(tr("sc.cohorts"))
    groups: dict[int, list[Fit]] = {}
    for i in targets:
        pre = a.D[i] == 0
        post = ~pre & ~a.launch[i]
        if not pre.any() or not post.any():
            raise NotIdentified(tr("sc.cohorts"))
        groups.setdefault(int(pre.sum()), []).append(fit(a, int(i), donors, pre, post, None))
    length = min(groups)
    cohorts = list(groups.values())
    x = np.stack([np.mean([history(f)[:, -length:] for f in group], axis=0) for group in cohorts])
    v = tune(x, pooling, [0, 0.25, 0.5, 0.75, 1], train) if len(groups) > 1 else 0.0
    weights = train(x, v)
    results: list[Fit] = []
    for group, w in zip(cohorts, weights, strict=True):
        first = group[0]
        if len(group) == 1 and len(groups) == 1:
            w = first.weights
        z = history(first) if len(group) == 1 else np.mean([history(f) for f in group], axis=0)
        w, _ = correct(z, w, "cv")
        results.extend(replace(f, weights=w, counterfactual=w @ a.Y[donors]) for f in group)
    return estimate(panel, "synth.staggered", ASSUMPTIONS, results, pooling=v)


def train(x: Float, v: float) -> Float:
    start = np.stack([solve(z.T, np.zeros(z.shape[1])).weights for z in x])
    if not v:
        return start
    x = x / (np.abs(x).max() or 1)

    def loss(w: Float) -> tuple[float, Float]:
        gaps = np.einsum("ij,ijt->it", w, x)
        blend = (1 - v) * gaps + v * gaps.mean(0)
        return float(np.sum(gaps * blend)), 2 * np.einsum("it,ijt->ij", blend, x)

    return optimize(start, loss)
