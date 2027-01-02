"""Weighted stacked comparisons."""

import numpy as np

from ..core.contracts import Panel
from ..core.effect import Effect
from ..core.errors import NotIdentified
from ..core.i18n import tr
from ..core.registry import method
from ._regression import horizons, regress, result, sample, separate
from .att_gt import _ASSUMPTIONS


@method(
    id="did.stacked",
    tier="certified",
    needs=Panel,
    estimands=("ATT",),
    designs=("staged",),
    assumptions=_ASSUMPTIONS,
    references=("doi:10.3386/w32054",),
    golden=("did_mpdta.stacked",),
    coverage=(
        "test_did.py::test_did",
        "test_regression_coverage.py::test_regression_coverage",
    ),
)
def stacked(
    panel: Panel, *, pre: int = 3, post: int = 3, level: float = 0.95, seed: int = 0
) -> Effect:
    """Pool complete windows assuming parallel trends and no anticipation (10.3386/w32054).

    A partial launch period leaves every window and appears only in tables["launch"].

    Examples
    --------
    >>> from prodlift.sim import panel
    >>> stacked(panel(n=100, periods=10, start=4, seed=17).data).estimand
    'ATT'
    """
    return separate(panel, lambda partial: _fit(panel, pre, post, level, partial))


def _fit(panel: Panel, pre: int, post: int, level: float, partial: bool) -> Effect:
    """Fit the event path and the pooled contrast on the same weighted stacks."""
    i, t, g, y, w = sample(panel, level, pre, post, partial=partial)
    m = len(panel.arrays().periods)
    events = horizons(panel, pre, post, partial)
    blocks = []
    for k in np.unique(g):
        if pre <= k < m - post:
            rows = np.flatnonzero(np.isin(t - k, [*events, -1]) & ((g == k) | (g > k + post)))
            if not np.any(g[rows] > k):
                raise NotIdentified(tr("did.support"))
            blocks.append((rows, np.full_like(rows, k)))
    if not blocks:
        raise NotIdentified(tr("did.support"))
    idx, start = map(np.concatenate, zip(*blocks, strict=True))
    group = start == g[idx]
    event = t[idx] - start
    weights = w[idx].copy()
    for k in np.unique(start):
        a = (start == k) & group
        b = (start == k) & ~group
        weights[b] *= (w[idx][a].sum() / w[idx][group].sum()) / (
            w[idx][b].sum() / w[idx][~group].sum()
        )
    dates = (event[:, None] == events).astype(float)
    stacks = (start[:, None] == np.unique(start)[1:]).astype(float)
    x = np.column_stack(
        (np.ones(len(idx)), stacks, group, dates, dates * group[:, None], stacks * group[:, None])
    )
    c = np.zeros((x.shape[1], len(events)))
    j = 2 + stacks.shape[1] + len(events)
    c[j : j + len(events)] = np.eye(len(events))
    att, phi = regress(panel, i[idx], y[idx], x, weights, (), c)
    # The pooled ATT and the event study are distinct regressions.
    # Each stack has separate treated and control intercepts.
    after = event >= 0
    pooled = np.column_stack(
        (np.ones(len(idx)), stacks, group, stacks * group[:, None], after, after & group)
    )
    target = np.eye(pooled.shape[1])[:, -1:]
    avg, score = regress(panel, i[idx], y[idx], pooled, weights, (), target)
    return result(
        panel,
        "stacked",
        level,
        events,
        att,
        phi,
        weights @ (dates * group[:, None]),
        overall=(avg[0], score[:, 0]),
    )
