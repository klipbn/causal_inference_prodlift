"""Two-way fixed effects."""

import numpy as np

from ..core.contracts import Panel
from ..core.effect import Effect
from ..core.registry import method
from ._regression import regress, result, sample
from .att_gt import _ASSUMPTIONS


@method(
    id="did.twfe",
    tier="certified",
    needs=Panel,
    estimands=("ATT",),
    designs=("staged",),
    assumptions=_ASSUMPTIONS,
    references=("doi:10.1257/aer.20181169",),
    golden=(
        "did_mpdta.twfe",
        "did_castle.cohort_first_post_year.twfe",
        "did_castle.cohort_one_year_earlier.twfe",
    ),
    coverage=(
        "test_did.py::test_did",
        "test_regression_coverage.py::test_regression_coverage",
    ),
)
def twfe(panel: Panel, *, event: bool = False, level: float = 0.95, seed: int = 0) -> Effect:
    """Project exposure or event indicators on unit and date effects. ATT requires homogeneous effects and parallel trends.

    See 10.1257/aer.20181169.

    Examples
    --------
    >>> from prodlift.sim import panel
    >>> twfe(panel(n=100, periods=10, start=4, seed=17).data).estimand
    'ATT'
    """
    i, t, g, y, w = sample(panel, level)
    if event:
        use = (g < len(panel.arrays().periods)) & (t != g - 1)
        events = np.unique((t - g)[use])
        x = (use[:, None] & ((t - g)[:, None] == events)).astype(float)
    else:
        events = np.array([0])
        x = (t >= g)[:, None].astype(float)
    att, phi = regress(panel, i, y, x, w, (i, t), np.eye(len(events)))
    return result(panel, "twfe", level, events, att, phi, w @ x)
