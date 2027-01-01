"""Local projections."""

import numpy as np

from ..core.contracts import Panel
from ..core.effect import Effect
from ..core.errors import NotIdentified
from ..core.i18n import tr
from ..core.registry import method
from ._regression import horizons, regress, result, sample, separate
from .att_gt import _ASSUMPTIONS


@method(
    id="did.lp",
    tier="validated",
    needs=Panel,
    estimands=("ATT",),
    designs=("staged",),
    assumptions=_ASSUMPTIONS,
    references=("doi:10.1002/jae.70000",),
    golden=(),
    coverage=(
        "test_did.py::test_did",
        "test_regression_coverage.py::test_regression_coverage",
    ),
)
def lp(panel: Panel, *, pre: int = 3, post: int = 3, level: float = 0.95, seed: int = 0) -> Effect:
    """Regress horizon changes on new adoption within date using clean controls under parallel trends.

    See 10.1002/jae.70000. The headline averages post horizons equally. A partial
    launch period is not one of them and appears only in tables["launch"].

    Examples
    --------
    >>> from prodlift.sim import panel
    >>> lp(panel(n=100, periods=10, start=4, seed=17).data).estimand
    'ATT'
    """
    sample(panel, level, pre, post)
    return separate(panel, lambda partial: _fit(panel, pre, post, level, partial))


def _fit(panel: Panel, pre: int, post: int, level: float, partial: bool) -> Effect:
    """Regress each long difference on adoption among clean controls."""
    a = panel.arrays()
    if a.cohort is None:
        raise NotIdentified(tr("did.reversal"))
    g = np.searchsorted(a.periods.astype(object), a.cohort.astype(object))
    events = horizons(panel, pre, post, partial)
    estimates = []
    scores = []
    for h in events:
        blocks = []
        for k in np.unique(g):
            if k >= len(a.periods) or k + h < 0 or k + h >= len(a.periods):
                continue
            valid = np.isfinite(a.Y[:, k + h]) & np.isfinite(a.Y[:, k - 1])
            if np.any(valid & (g == k)) and np.any(valid & (g > max(k, k + h))):
                rows = np.flatnonzero(valid & ((g == k) | (g > max(k, k + h))))
                blocks.append((rows, np.full_like(rows, k)))
        if not blocks:
            raise NotIdentified(tr("did.support"))
        i, t = map(np.concatenate, zip(*blocks, strict=True))
        y = a.Y[i, t + h] - a.Y[i, t - 1]
        x = (g[i] == t).astype(float)[:, None]
        att, phi = regress(panel, i, y, x, a.weights[i, t + h], (t,), np.ones((1, 1)))
        estimates.append(att[0])
        scores.append(phi[:, 0])
    return result(
        panel,
        "lp",
        level,
        events,
        np.array(estimates),
        np.column_stack(scores),
        np.ones(len(events)),
    )
