"""Untreated fixed effects and two-stage cluster inference."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import t as student

from ..core._panel import PanelArrays
from ..core.checks import Check
from ..core.contracts import Panel
from ..core.effect import Effect, Interval, decide_claim
from ..core.errors import DataProblem, NotIdentified
from ..core.i18n import tr
from ..core.registry import method
from ._cells import _COLUMNS, Float
from ._few import few_clusters
from .aggregate import Codes, Summary, cluster_df, intervals, summarize
from .att_gt import _ASSUMPTIONS, _validate


@dataclass
class _Fit:
    w: Float
    shares: Float
    inverse: Float

    def residual(self, y: Float) -> Float:
        """Eliminate unit intercepts before solving for date effects."""
        centered = y - (self.shares * y).sum(1, keepdims=True)
        dates = self.inverse @ (self.w * centered).sum(0)
        return np.asarray(centered - dates + self.shares @ dates[:, None], dtype=np.float64)

    def score(self, r: Float, target: Float, j: int) -> Float:
        """Apply the transpose of untreated prediction to a cell contrast."""
        demand = -(target @ self.shares)
        demand[j] += 1
        dates = self.inverse @ demand
        load = self.w * (dates - self.shares @ dates[:, None]) + self.shares * target[:, None]
        return np.asarray(target * r[:, j] - (load * r).sum(1), dtype=np.float64)


def _fit(a: PanelArrays) -> _Fit:
    w = np.where((a.D == 0) & np.isfinite(a.Y) & ~a.launch, a.weights, 0.0)
    mass = w.sum(1, keepdims=True)
    if np.any(mass <= 0):
        raise NotIdentified(tr("did.support"))
    shares = w / mass
    info = np.diag(w.sum(0)) - w.T @ shares
    # Normalize the first date to zero, retaining singleton units.
    block = info[1:, 1:]
    if not block.size or np.linalg.matrix_rank(block) < len(block):
        raise NotIdentified(tr("did.support"))
    return _Fit(w, shares, np.pad(np.linalg.inv(block), ((1, 0), (1, 0))))


def _pretrend(fit: _Fit, r: Float, onset: Codes, codes: Codes, level: float) -> pd.DataFrame:
    """Regress untreated outcomes on leads and both effects, omitting -1."""
    n, m = r.shape
    event = np.arange(m) - onset[:, None]
    use = (fit.w > 0) & (onset[:, None] < m) & (event < -1)
    leads = np.unique(event[use])
    table = pd.DataFrame({"event": leads})
    if not len(leads):
        return pd.DataFrame(columns=["event", "att", "se", "low", "high"])
    x = np.stack([fit.residual((use & (event == k)).astype(float)) for k in leads], axis=2)
    flat = x.reshape(n * m, -1)
    gram = flat.T @ (fit.w.reshape(-1, 1) * flat)
    if np.linalg.matrix_rank(gram) < len(leads):
        raise NotIdentified(tr("did.support"))
    inv = np.linalg.inv(gram)
    beta = inv @ (flat.T @ (fit.w * r).ravel())
    score = np.einsum("ij,ijk->ik", fit.w * (r - x @ beta), x)
    table["att"] = beta
    intervals(table, n * score @ inv, codes, level, None)
    return table


def _cells(
    panel: Panel, a: PanelArrays, fit: _Fit, r: Float, onset: Codes
) -> tuple[pd.DataFrame, Float]:
    times = panel.data[panel.time].drop_duplicates().sort_values().array
    rows = []
    columns = []
    n, m = r.shape
    for start in np.unique(onset):
        for j in range(start, m):
            use = (onset == start) & (a.D[:, j] == 1) & np.isfinite(a.Y[:, j])
            if not use.any():
                continue
            w = np.where(use, a.weights[:, j], 0.0)
            target = w / w.sum()
            att = target @ r[:, j]
            columns.append(n * (fit.score(r, target, j) - target * att))
            rows.append(
                (
                    times[start],
                    times[j],
                    None,
                    j - start,
                    bool(a.launch[use, j].any()),
                    att,
                    use.sum(),
                    (fit.w[:, j] > 0).sum(),
                    w.sum(),
                    j,
                    j,
                    start,
                )
            )
    if not rows:
        raise NotIdentified(tr("did.support"))
    return pd.DataFrame(rows, columns=_COLUMNS), np.column_stack(columns)


@method(
    id="did.imputation",
    tier="certified",
    needs=Panel,
    estimands=("ATT",),
    designs=("staged",),
    assumptions=_ASSUMPTIONS,
    references=("arXiv:2108.12419", "arXiv:2207.05943"),
    golden=tuple(
        f"{data}.{ref}"
        for data in (
            "did_mpdta",
            "did_castle.cohort_first_post_year",
            "did_castle.cohort_one_year_earlier",
        )
        for ref in ("imputation_bjs", "two_stage_gardner")
    ),
    coverage=(
        "test_did.py::test_did",
        "test_imputation_coverage.py::test_imputation",
    ),
)
def imputation(
    panel: Panel,
    *,
    se: str = "bjs",
    aggregate: str = "simple",
    bands: str = "pointwise",
    balance_horizon: int | None = None,
    level: float = 0.95,
    seed: int = 0,
) -> Effect:
    """Average treated residuals from an untreated unit and time regression.

    Requires additive untreated means, overlap and no anticipation.
    BJS conditions on assignment and centers effects by cohort and date
    (arXiv:2108.12419). Gardner GMM estimates weights jointly with the
    first stage (arXiv:2207.05943). The pretrend table uses a separate
    untreated regression relative to the last pre-treatment period.

    Examples
    --------
    >>> from prodlift.sim import panel
    >>> result = imputation(panel(n=100, periods=6, start=2, seed=17).data)
    >>> result.estimand
    'ATT'
    """
    _validate("never", "reg", "varying", 0, level, aggregate, bands, balance_horizon)
    if se not in ("bjs", "gmm"):
        raise DataProblem(tr("did.options"))
    a = panel.arrays()
    if a.cohort is None:
        raise NotIdentified(tr("did.reversal"))
    codes, labels = pd.factorize(a.clusters)
    if len(labels) < 2:
        raise NotIdentified(tr("did.support"))
    onset = np.searchsorted(a.periods.astype(object), a.cohort.astype(object))
    fit = _fit(a)
    r = fit.residual(np.nan_to_num(a.Y))
    table, phi = _cells(panel, a, fit, r, onset)
    rng = np.random.default_rng(seed) if bands == "uniform" else None
    intervals(table, phi, codes, level, rng if aggregate == "simple" else None)
    first = int(panel.cohort_meaning == "includes_launch")
    summary = summarize(
        a, table, phi, codes, aggregate, balance_horizon, first, level, rng, fixed=se == "bjs"
    )
    summary.tables["pretrend"] = _pretrend(fit, r, onset, codes, level)
    few = few_clusters(a, onset, by_cohort=True)
    return _result(panel, a, len(labels), summary, level, se, few)


def _result(
    panel: Panel,
    a: PanelArrays,
    count: int,
    summary: Summary,
    level: float,
    mode: str,
    few: tuple[Check, ...],
) -> Effect:
    value, se = summary.value, summary.se
    checks = (*panel.issues(), *summary.checks, *few)
    df = cluster_df(count)
    q = student.ppf((1 + level) / 2, df)
    return Effect(
        "did.imputation",
        panel.outcome,
        "ATT",
        Interval(value, value - q * se, value + q * se),
        se=se,
        p_value=float(2 * student.sf(abs(value / se), df)) if se else None,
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
        claim=decide_claim("did.imputation", "staged", checks),
        assumptions=_ASSUMPTIONS,
        tables=summary.tables,
        influence=summary.influence,
        meta={"se": mode, "fingerprint": panel.fingerprint()},
    )
