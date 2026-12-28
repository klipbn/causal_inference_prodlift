"""Callaway and Sant'Anna panel estimator."""

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.stats import norm

from ..core._panel import PanelArrays
from ..core.contracts import Panel
from ..core.effect import Effect, Interval, decide_claim
from ..core.errors import DataProblem, NotIdentified
from ..core.i18n import tr
from ..core.registry import method
from ._cells import Float, cells, standard_error

_ASSUMPTIONS = ("parallel_trends", "no_anticipation", "overlap")


def simple(
    a: PanelArrays, table: pd.DataFrame, phi: Float, clusters: NDArray[np.intp]
) -> tuple[float, float]:
    post = table[(table.event >= 0) & ~table.launch]
    if post.empty:
        raise NotIdentified(tr("did.support"))
    mass = post.weight.sum()
    value = float(post.weight @ post.att / mass)
    f = np.zeros(len(a.Y))
    assert a.cohort is not None
    onset = np.searchsorted(a.periods.astype(object), a.cohort.astype(object))
    for row in post.itertuples():
        f += phi[:, row.Index] * row.weight
        # Cohort shares are estimated on the same sample as the cells.
        member = (onset == row.start) & np.isfinite(a.Y[:, row.j]) & np.isfinite(a.Y[:, row.k])
        f[member] += len(f) * a.weights[member, row.j] * (row.att - value)
    return value, float(standard_error(f / mass, clusters))


@method(
    id="did.att_gt",
    needs=Panel,
    tier="validated",
    estimands=("ATT",),
    designs=("staged",),
    assumptions=_ASSUMPTIONS,
    references=("arXiv:1803.09015",),
    golden=(
        "did_mpdta.r_did_attgt",
        "did_mpdta.cs_never_dr_lpop",
        "did_mpdta.cs_never_ipw_lpop",
        "did_castle.cohort_first_post_year.cs_never_dr",
        "did_castle.cohort_one_year_earlier.cs_never_dr",
    ),
    coverage=("test_did_cells_coverage.py::test_att_gt",),
)
def att_gt(
    panel: Panel,
    *,
    control: str = "not_yet",
    method: str = "dr",
    base: str = "varying",
    anticipation: int = 0,
    aggregate: str = "simple",
    bands: str = "pointwise",
    balance_horizon: int | None = None,
    level: float = 0.95,
    seed: int = 0,
) -> Effect:
    """Estimate group-time ATT under conditional parallel trends and overlap.

    Compare changes since baseline with untreated controls (arXiv:1803.09015).
    No response is allowed before the specified anticipation window.
    DR combines control regression and odds weighting. The simple
    summary weights post-launch cells by treated mass.

    Examples
    --------
    >>> df = pd.DataFrame(dict(i=[1,1,2,2,3,3,4,4], t=[1,2]*4,
    ...                        y=[0,3,0,4,0,1,0,2], g=[2]*4+[0]*4))
    >>> att_gt(Panel(df,"i","t","y",cohort="g")).absolute.value
    2.0
    """
    if (
        control not in ("never", "not_yet")
        or method not in ("reg", "ipw", "dr")
        or base not in ("varying", "universal")
        or not isinstance(anticipation, int)
        or anticipation < 0
        or not 0 < level < 1
        or (aggregate, bands, balance_horizon) != ("simple", "pointwise", None)
    ):
        raise DataProblem(tr("did.options"))
    a = panel.arrays()
    table, phi = cells(panel, a, control, method, base, anticipation)
    return _result(panel, a, table, phi, level)


def _result(panel: Panel, a: PanelArrays, table: pd.DataFrame, phi: Float, level: float) -> Effect:
    clusters, labels = pd.factorize(a.clusters)
    if len(labels) < 2:
        raise NotIdentified(tr("did.support"))
    table["se"] = standard_error(phi, clusters)
    q = norm.ppf((1 + level) / 2)
    table["low"] = table.att - q * table.se
    table["high"] = table.att + q * table.se
    value, se = simple(a, table, phi, clusters)
    return Effect(
        "did.att_gt",
        panel.outcome,
        "ATT",
        Interval(value, value - q * se, value + q * se),
        se=se,
        p_value=float(2 * norm.sf(abs(value / se))) if se else None,
        level=level,
        inference="cluster",
        n={
            "units": len(a.Y),
            "treated": int((a.D == 1).any(axis=1).sum()),
            "periods": len(a.periods),
            "clusters": len(labels),
            "rows": len(panel.data),
        },
        checks=panel.issues(),
        claim=decide_claim("did.att_gt", "staged", panel.issues()),
        assumptions=_ASSUMPTIONS,
        tables={"group_time": table.drop(columns=["j", "k", "start"])},
        influence=phi,
        meta={"fingerprint": panel.fingerprint()},
    )
