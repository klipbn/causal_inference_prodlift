"""Rank transport in a two-period panel."""

import numpy as np
from numpy.typing import ArrayLike

from prodlift.core.contracts import Panel
from prodlift.core.effect import Effect, EffectTable
from prodlift.core.errors import NotIdentified
from prodlift.core.i18n import tr
from prodlift.core.registry import method

from .effect import Float, density, grid, quantile, result

ASSUMPTIONS = ("qte.ranks",)


def _scores(t: Float, c: Float, p: Float, x: Float, a: Float, b: Float) -> Float:
    # Differentiate Q11(p) - Q01(F00(Q10(p))) preserving within-unit pairs.
    wt, wc = np.ones(len(t)), np.ones(len(c))
    slope = density(c[:, 0], x, wc) / density(t[:, 0], x, wt)
    f = density(c[:, 1], b, wc)
    treated = (p - (t[:, 1, None] <= a)) / density(t[:, 1], a, wt) - slope * (
        p - (t[:, 0, None] <= x)
    ) / f
    controls = ((c[:, 1, None] <= b).astype(float) - (c[:, 0, None] <= x)) / f
    return np.vstack([treated / len(t), controls / len(c)])


@method(
    id="qte.changes_in_changes",
    needs=Panel,
    estimands=("QTT",),
    designs=("staged",),
    assumptions=ASSUMPTIONS,
    references=("doi:10.1111/j.1468-0262.2006.00668.x",),
    tier="validated",
    coverage=("test_qte.py::test_qte",),
    inference="influence",
)
def changes_in_changes(
    panel: Panel, *, q: ArrayLike, level: float = 0.95, seed: int = 0
) -> Effect | EffectTable:
    """Estimate Athey and Imbens (2006) Q11(q) - Q01(F00(Q10(q))).

    Requires independent units, stable within-group rank distributions,
    common monotone untreated responses and overlapping baseline support.
    Continuous inference uses smooth positive densities and paired scores.
    With ties transport both edges of the baseline atom, using the strict
    inverse at its open left edge. These bounds are not confidence limits.
    Vector q returns an EffectTable with joint bands in tables["quantiles"].

    Examples
    --------
    >>> import pandas as pd
    >>> df = pd.DataFrame(dict(i=[1,1,2,2,3,3,4,4],t=[0,1]*4,
    ...     y=[1,2,3,4,1,5,3,7],d=[0]*4+[0,1]*2))
    >>> changes_in_changes(Panel(df,"i","t","y",treated="d"),q=.5).absolute.value
    3.0
    """
    p = grid(q, level)
    z = panel.arrays()
    if (
        z.Y.shape[1] != 2
        or not np.isfinite(z.Y).all()
        or not np.isin(z.D, [0, 1]).all()
        or z.D[:, 0].any()
        or z.launch.any()
        or panel.weight
        or panel.cluster
        or panel.denominator
    ):
        raise NotIdentified(tr("qte.panel"))
    mask = z.D[:, 1] == 1
    t, c = z.Y[mask], z.Y[~mask]
    if min(len(t), len(c)) < 2:
        raise NotIdentified(tr("qte.panel"))
    wt, wc = np.ones(len(t)), np.ones(len(c))
    a = quantile(t[:, 1], p, wt)
    x = quantile(t[:, 0], p, wt)
    if np.any((x < c[:, 0].min()) | (x > c[:, 0].max())):
        raise NotIdentified(tr("qte.support"))
    rank = (c[:, 0, None] <= x).mean(axis=0)
    b = quantile(c[:, 1], rank, wc)
    ties = any(len(np.unique(v)) < len(v) for v in (*t.T, *c.T))
    scores = None
    lower = b
    if ties:
        left = (c[:, 0, None] < x).mean(axis=0)
        lower = quantile(c[:, 1], left, wc, strict=True)
        lower = np.minimum(lower, b)
    else:
        paired = _scores(t, c, p, x, a, b)
        scores = np.empty_like(paired)
        scores[mask], scores[~mask] = paired[: len(t)], paired[len(t) :]
    return result(
        panel, q, p, a, b, scores, (a - b, a - lower), level, seed, ASSUMPTIONS, len(z.Y), len(t)
    )
