"""Interaction-weighted event study."""

from ..core.contracts import Panel
from ..core.effect import Effect
from ..core.errors import DataProblem
from ..core.i18n import tr
from ..core.registry import method
from ._regression import cells, separate
from .att_gt import _ASSUMPTIONS


@method(
    id="did.interaction_weighted",
    tier="certified",
    needs=Panel,
    estimands=("ATT",),
    designs=("staged",),
    assumptions=_ASSUMPTIONS,
    references=("arXiv:1804.05785",),
    golden=(
        "did_mpdta.sun_abraham",
        "did_castle.cohort_first_post_year.sun_abraham",
        "did_castle.cohort_one_year_earlier.sun_abraham",
    ),
    coverage=(
        "test_did.py::test_did",
        "test_regression_coverage.py::test_regression_coverage",
    ),
)
def interaction_weighted(
    panel: Panel, *, control: str = "never", level: float = 0.95, seed: int = 0
) -> Effect:
    """Average cohort-by-event slopes by treated mass under parallel trends with never-treated controls.

    See arXiv:1804.05785. A partial launch period appears only in tables["launch"].

    Examples
    --------
    >>> from prodlift.sim import panel
    >>> interaction_weighted(panel(n=100, periods=10, start=4, seed=17).data).estimand
    'ATT'
    """
    if control != "never":
        raise DataProblem(tr("did.options"))
    return separate(panel, lambda partial: cells(panel, level, True, partial))
