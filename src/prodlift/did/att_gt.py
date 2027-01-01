"""Callaway and Sant'Anna panel estimator."""

from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.stats import t as student

from ..core._panel import PanelArrays, advise_memory
from ..core.checks import Check
from ..core.contracts import Panel
from ..core.effect import Effect, Interval, decide_claim
from ..core.errors import DataProblem, NotIdentified
from ..core.i18n import tr
from ..core.registry import method
from ._cells import cells
from ._few import few_clusters
from .aggregate import Summary, calibration, intervals, summarize

_ASSUMPTIONS = ("parallel_trends", "no_anticipation", "overlap")


@method(
    id="did.att_gt",
    needs=Panel,
    tier="certified",
    estimands=("ATT",),
    designs=("staged",),
    assumptions=_ASSUMPTIONS,
    references=("arXiv:1803.09015", "arXiv:2612.31780"),
    golden=(
        "did_mpdta.r_did_attgt",
        "did_mpdta.r_did_aggte",
        "did_mpdta.cs_never_dr_lpop",
        "did_mpdta.cs_never_ipw_lpop",
        "did_castle.cohort_first_post_year.cs_never_dr",
        "did_castle.cohort_one_year_earlier.cs_never_dr",
    ),
    coverage=(
        "test_delayed_panel.py::test_delayed_panel",
        "test_did.py::test_did",
        "test_did_cells_coverage.py::test_att_gt",
    ),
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
    summary weights post-launch cells by treated mass. Group summaries
    weight cohorts by mean mass. Calendar and event summaries average
    post-treatment dates or horizons equally. Influence columns follow
    the selected table (group_time for simple). Event covariance uses
    the same row order. Uniform bands use Gaussian cluster multipliers.
    SE and covariance retain the R did influence normalization. Pointwise
    inference uses t(G-K) and scales variance by G/(G-K). For independent
    units K counts cohort means including never-treated units. With larger
    clusters use the cluster mean correction K=1.
    balance_horizon=H retains cohorts observed from the first full
    period (1 for includes_launch, otherwise 0) through H and keeps
    common leads. Changing cohorts can mimic dynamics (arXiv:2612.31780).

    For maturity_mode="correct", independent pre-panel cohorts estimate
    inverse cumulative lag shares. Add their joint delta covariance to
    cluster covariance, assuming stable timing across dates and arms.

    Examples
    --------
    >>> df = pd.DataFrame(dict(i=[1,1,2,2,3,3,4,4], t=[1,2]*4,
    ...                        y=[0,3,0,4,0,1,0,2], g=[2]*4+[0]*4))
    >>> att_gt(Panel(df,"i","t","y",cohort="g")).absolute.value
    2.0
    """
    _validate(control, method, base, anticipation, level, aggregate, bands, balance_horizon)
    advise_memory(panel.data, "did.att_gt")
    return _estimate(
        panel, control, method, base, anticipation, aggregate, bands, balance_horizon, level, seed
    )


def _delay_scores(
    panel: Panel,
    a: PanelArrays,
    control: str,
    method: str,
    base: str,
    anticipation: int,
    clusters: np.ndarray,
    kind: str,
    horizon: int | None,
    first: int,
    level: float,
    fitted: int,
) -> dict[str, np.ndarray]:
    # All contrasts are linear in outcomes for fixed weights and design.
    # QR preserves the score Gram matrix with at most T directions.
    assert panel._adjustment is not None
    scores = panel._adjustment.sensitivity
    active = np.any(scores != 0, axis=0)
    result: dict[str, list[np.ndarray]] = {}
    for direction in np.linalg.qr(scores[:, active], mode="r"):
        y = np.zeros_like(a.Y)
        y[:, active] = a.Y[:, active] * direction
        y[~np.isfinite(a.Y)] = np.nan
        shifted = replace(a, Y=y)
        table, phi = cells(panel, shifted, control, method, base, anticipation)
        part = summarize(
            shifted, table, phi, clusters, kind, horizon, first, level, None, fitted=fitted
        )
        result.setdefault("joint", []).append(np.array([part.value, part.base]))
        for key, path in part.tables.items():
            if "att" in path:
                result.setdefault(key, []).append(path.att.to_numpy())
    return {key: np.stack(rows) for key, rows in result.items()}


def _result(
    panel: Panel,
    a: PanelArrays,
    count: int,
    summary: Summary,
    level: float,
    base: str,
    anticipation: int,
    fitted: int,
    few: tuple[Check, ...],
) -> Effect:
    value, se = summary.value, summary.se
    checks = (*panel.issues(), *summary.checks, *few)
    df, scale = calibration(count, fitted)
    q = student.ppf((1 + level) / 2, df) * scale
    return Effect(
        "did.att_gt",
        panel.outcome,
        "ATT",
        Interval(value, value - q * se, value + q * se),
        se=se,
        p_value=float(2 * student.sf(abs(value / (se * scale)), df)) if se else None,
        level=level,
        inference="cluster",
        n={
            "units": len(a.Y),
            "treated": int((a.D == 1).any(axis=1).sum()),
            "periods": len(a.periods),
            "clusters": count,
            "rows": len(panel.data),
        },
        observed=value + summary.base,
        counterfactual=summary.base,
        relative=summary.ratio,
        checks=checks,
        claim=decide_claim("did.att_gt", "staged", checks),
        assumptions=_ASSUMPTIONS,
        tables=summary.tables,
        influence=summary.influence,
        meta={"base": base, "anticipation": anticipation, "fingerprint": panel.fingerprint()},
    )


def _validate(
    control: str,
    method: str,
    base: str,
    anticipation: int,
    level: float,
    aggregate: str,
    bands: str,
    balance_horizon: int | None,
) -> None:
    if (
        control not in ("never", "not_yet")
        or method not in ("reg", "ipw", "dr")
        or base not in ("varying", "universal")
        or not isinstance(anticipation, int)
        or anticipation < 0
        or not 0 < level < 1
        or aggregate not in ("simple", "group", "event", "calendar")
        or bands not in ("pointwise", "uniform")
        or (
            balance_horizon is not None
            and (aggregate != "event" or type(balance_horizon) is not int or balance_horizon < 0)
        )
    ):
        raise DataProblem(tr("did.options"))


def _estimate(
    panel: Panel,
    control: str,
    method: str,
    base: str,
    anticipation: int,
    aggregate: str,
    bands: str,
    balance_horizon: int | None,
    level: float,
    seed: int,
) -> Effect:
    a = panel.arrays()
    table, phi = cells(panel, a, control, method, base, anticipation)
    clusters, count, fitted = _cluster_support(a)
    rng = np.random.default_rng(seed) if bands == "uniform" else None
    first_post = int(panel.cohort_meaning == "includes_launch")
    extra = None
    if panel._adjustment is not None:
        extra = _delay_scores(
            panel,
            a,
            control,
            method,
            base,
            anticipation,
            clusters,
            aggregate,
            balance_horizon,
            first_post,
            level,
            fitted,
        )
    intervals(
        table,
        phi,
        clusters,
        level,
        rng if aggregate == "simple" else None,
        fitted=fitted,
        extra=extra["group_time"] if extra else None,
    )
    summary = summarize(
        a,
        table,
        phi,
        clusters,
        aggregate,
        balance_horizon,
        first_post,
        level,
        rng,
        fitted=fitted,
        extra=extra,
    )
    assert a.cohort is not None
    onset = np.searchsorted(a.periods.astype(object), a.cohort.astype(object))
    few = few_clusters(a, onset, never=control == "never")
    return _result(panel, a, count, summary, level, base, anticipation, fitted, few)


def _cluster_support(a: PanelArrays) -> tuple[np.ndarray, int, int]:
    clusters, labels = pd.factorize(a.clusters)
    if len(labels) < 2:
        raise NotIdentified(tr("did.support"))
    assert a.cohort is not None
    fitted = len(np.unique(a.cohort)) if len(labels) == len(clusters) else 1
    if fitted >= len(labels):
        raise NotIdentified(tr("did.support"))
    return clusters, len(labels), fitted
