"""Two-period panel comparisons."""

import warnings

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
from ..stats.delta import relative
from ._cells import Float, Mask, cluster_sums, pair
from ._few import few_groups
from .aggregate import cluster_df

_ASSUMPTIONS = ("parallel_trends", "no_anticipation", "overlap")


def _groups(a: PanelArrays, level: float) -> Mask:
    if not 0 < level < 1 or len(a.periods) != 2:
        raise DataProblem(tr("did.periods"))
    if not np.isfinite(a.Y).all() or a.D[:, 0].any() or a.launch.any():
        raise NotIdentified(tr("did.periods"))
    return np.asarray(a.D[:, 1] == 1, dtype=bool)


def _result(
    panel: Panel,
    a: PanelArrays,
    target: Mask,
    value: float,
    f: Float,
    level: float,
    name: str,
    assumptions: tuple[str, ...],
    *groups: Mask,
    leverage: bool = False,
) -> Effect:
    codes, labels = pd.factorize(a.clusters)
    if len(labels) < 2:
        raise NotIdentified(tr("did.support"))
    w = a.weights[:, 1] * target
    w /= w.sum()
    observed = float(w @ a.Y[:, 1])
    base = observed - value
    n = len(w)
    # Shared units and clusters induce covariance with the untreated prediction.
    scores = n * np.column_stack((f, w * (a.Y[:, 1] - observed) - f))
    corrected = False
    if leverage and len(labels) == n and not panel.covariates:
        # Each unit pulls its cell mean toward itself by its share of the weight.
        cells = np.column_stack((target, *groups)).argmax(axis=1)
        share = np.mean([v / np.bincount(cells, v)[cells] for v in a.weights.T], axis=0)
        corrected = bool(np.all(share < 1))
        if corrected:
            scores /= np.sqrt(1 - share)[:, None]
    joint = cluster_sums(scores, codes)
    cov = joint.T @ joint
    se = float(np.sqrt(cov[0, 0]))
    q = student.ppf((1 + level) / 2, df := cluster_df(len(labels)))
    few = few_groups(a, target, *groups, corrected=corrected)
    checks = (*panel.issues(), *few, Check("did.single_pre", "skip"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        ratio = relative(value, base, cov, level=level, df=df)
    if ratio is None:
        checks += (Check("stats.unbounded", "warn"),)
    return Effect(
        name,
        panel.outcome,
        "ATT",
        Interval(value, value - q * se, value + q * se),
        se=se,
        p_value=float(2 * student.sf(abs(value / se), df)) if se else None,
        level=level,
        inference="cluster",
        n={
            "units": n,
            "treated": int(target.sum()),
            "clusters": len(labels),
            "periods": 2,
            "rows": len(panel.data),
        },
        observed=observed,
        counterfactual=base,
        relative=None if ratio is None else Interval(*ratio),
        checks=checks,
        claim=decide_claim(name, "staged", checks),
        assumptions=assumptions,
        influence=scores[:, :1],
        meta={"fingerprint": panel.fingerprint()},
    )


@method(
    id="did.two_by_two",
    needs=Panel,
    tier="certified",
    estimands=("ATT",),
    designs=("staged",),
    assumptions=_ASSUMPTIONS,
    references=("arXiv:1812.01723",),
    golden=("did_mpdta.r_did_attgt",),
    coverage=(
        "test_did.py::test_did",
        "test_did_simple_coverage.py::test_pair_coverage",
    ),
)
def two_by_two(panel: Panel, *, method: str = "dr", level: float = 0.95, seed: int = 0) -> Effect:
    """Compare treated and control changes under conditional parallel trends.

    Requires one untreated baseline, one post period, no anticipation and
    overlap. Use baseline regression (reg), odds weighting (ipw) or both
    (dr, arXiv:1812.01723). The latter needs one correct nuisance model.

    Examples
    --------
    >>> d = pd.DataFrame(dict(i=[1,1,2,2,3,3,4,4], t=[1,2]*4,
    ...                       y=[0,3,0,4,0,1,0,2], g=[2]*4+[0]*4))
    >>> two_by_two(Panel(d,"i","t","y",cohort="g")).absolute.value
    2.0
    """
    if method not in ("reg", "dr", "ipw"):
        raise DataProblem(tr("did.options"))
    a = panel.arrays()
    z = _groups(a, level)
    if not z.any() or z.all():
        raise NotIdentified(tr("did.support"))
    value, f = pair(a, 1, 0, np.ones_like(z), z, method)
    return _result(panel, a, z, value, f, level, "did.two_by_two", _ASSUMPTIONS, ~z)
