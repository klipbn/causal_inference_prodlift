"""First-switch comparisons for reversible binary treatments."""

import warnings

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.stats import t as student

from ..core._panel import PanelArrays
from ..core.checks import Check
from ..core.contracts import Panel
from ..core.effect import Effect, Interval, decide_claim
from ..core.errors import DataProblem, NotIdentified
from ..core.i18n import tr
from ..core.registry import method
from ..stats.delta import relative
from ._cells import cluster_sums
from ._few import few_clusters
from .aggregate import Part, _overall, cluster_df, intervals

_ASSUMPTIONS = ("did.status_quo", "no_anticipation", "overlap")
Mask = NDArray[np.bool_]


def _contrast(
    a: PanelArrays, treated: Mask, controls: Mask, start: int, end: int, sign: int = 1
) -> Part:
    """Differentiate the signed change contrast and the lower-exposure mean."""
    w = a.weights[:, end]
    mass = float(w[treated].sum())
    tw = w * treated / mass
    cw = w * controls / w[controls].sum()
    diff = a.Y[:, end] - a.Y[:, start]
    dt, dc = tw @ diff, cw @ diff
    att = sign * (dt - dc)
    y = tw @ a.Y[:, end]
    f = sign * (tw * (diff - dt) - cw * (diff - dc))
    # For a switch out, the observed outcome is already the lower path.
    base = y - (sign == 1) * att
    b = tw * (a.Y[:, end] - y) - (sign == 1) * f
    return Part(np.array([att, base]), len(w) * np.column_stack((f, b)), mass, w * treated)


def _table(key: str, parts: dict[int | float, Part]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            key: list(parts),
            "att": [p.value[0] for p in parts.values()],
            "units": [np.count_nonzero(p.members) for p in parts.values()],
        }
    )


def _result(
    panel: Panel,
    a: PanelArrays,
    name: str,
    assumptions: tuple[str, ...],
    key: str,
    parts: dict[int | float, Part],
    overall: Part,
    checks: list[Check],
    level: float,
    launch: Part | None = None,
) -> Effect:
    codes, labels = pd.factorize(a.clusters)
    if len(labels) < 2:
        raise NotIdentified(tr("did.support"))
    scale = np.sqrt(len(labels) / (len(labels) - 1)) if name == "did.switchers" else 1.0
    phi = scale * np.column_stack([p.influence[:, 0] for p in parts.values()])
    tables = {key: _table(key, parts)}
    intervals(tables[key], phi, codes, level, None)
    if launch is not None:
        tables["launch"] = _table("event", {0: launch})
        intervals(tables["launch"], scale * launch.influence[:, :1], codes, level, None)
    joint = scale * cluster_sums(overall.influence, codes)
    cov = joint.T @ joint
    att, base = map(float, overall.value)
    se = float(np.sqrt(cov[0, 0]))
    df = cluster_df(len(labels))
    q = student.ppf((1 + level) / 2, df)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        ratio = relative(att, base, cov, level=level, df=df)
    if ratio is None:
        checks.append(Check("stats.unbounded", "warn"))
    issues = (*panel.issues(), *checks)
    return Effect(
        name,
        panel.outcome,
        "ATT",
        Interval(att, att - q * se, att + q * se),
        level=level,
        se=se,
        p_value=float(2 * student.sf(abs(att / se), df)) if se else None,
        inference="cluster",
        n={
            "units": len(a.Y),
            "treated": int(np.count_nonzero(overall.members)),
            "periods": len(a.periods),
            "clusters": len(labels),
            "rows": len(panel.data),
        },
        observed=att + base,
        counterfactual=base,
        relative=Interval(*ratio) if ratio else None,
        checks=issues,
        claim=decide_claim(name, "staged", issues),
        assumptions=assumptions,
        tables=tables,
        influence=phi,
        meta={"fingerprint": panel.fingerprint()},
    )


def _event(a: PanelArrays, first: NDArray[np.intp], h: int) -> Part | None:
    parts = []
    for g in np.unique(first):
        # Placebo k mirrors the k-period comparison and its control risk set.
        last = g + max(h, -h - 1)
        if last >= a.Y.shape[1] or g + h - 1 < 0:
            continue
        start, end = (g - 1, g + h) if h >= 0 else (g - 1 + h, g - 1)
        for initial in (0, 1):
            same = a.D[:, 0] == initial
            treated = same & (first == g)
            controls = same & (first > last)
            if treated.any() and controls.any():
                parts.append(_contrast(a, treated, controls, start, end, 1 - 2 * initial))
    return _overall(parts, group=True, fixed=False) if parts else None


@method(
    id="did.switchers",
    needs=Panel,
    tier="validated",
    estimands=("ATT",),
    designs=("staged",),
    assumptions=_ASSUMPTIONS,
    references=("arXiv:2007.04267",),
    golden=("did_mpdta.r_did_attgt",),
    coverage=(
        "test_did.py::test_did",
        "test_did_switchers.py::test_switchers_and_dose",
    ),
)
def switchers(
    panel: Panel,
    *,
    horizon: int | None = None,
    placebo: int = 1,
    level: float = 0.95,
    seed: int = 0,
) -> Effect:
    """Estimate signed first-switch effects (arXiv:2007.04267).

    Assume parallel status-quo trends by initial treatment and no anticipation.
    Compare changes since the last pre-switch period to units still on the
    initial path. Reverse the sign for exits and weight by switcher mass.
    The headline is the requested horizon, including later path changes, by
    default the first full period after the switch. With includes_launch the
    partially exposed switch period (horizon 0) appears only in tables["launch"].
    Negative events are mirrored pre-switch contrasts where supported.
    Cluster variances include the G/(G-1) correction.

    Examples
    --------
    >>> df = pd.DataFrame(dict(i=[1,1,2,2], t=[1,2]*2, y=[0,3,0,1], d=[0,1,0,0]))
    >>> switchers(Panel(df,"i","t","y",treated="d")).absolute.value
    2.0
    """
    # Reversals leave PanelArrays.launch empty, so read the meaning of the switch date.
    partial = panel.cohort_meaning == "includes_launch"
    horizon = int(partial) if horizon is None else horizon
    if any(type(x) is not int or x < 0 for x in (horizon, placebo)):
        raise DataProblem(tr("did.horizons"))
    if not 0 < level < 1:
        raise DataProblem(tr("did.level"))
    a = panel.arrays()
    if np.isnan(a.D).any():
        raise DataProblem(tr("did.complete"))
    n = a.D.shape[1]
    if horizon >= n - 1:
        raise NotIdentified(tr("did.support"))
    changed = a.D != a.D[:, [0]]
    first = np.where(changed.any(axis=1), changed.argmax(axis=1), n)
    parts: dict[int | float, Part] = {}
    for h in range(-min(placebo, n - 2), horizon + 1):
        part = _event(a, first, h)
        if part is not None:
            parts[h] = part
    if horizon not in parts:
        raise NotIdentified(tr("did.support"))
    # Joiners and leavers have separate controls. Check the larger group of switchers.
    joins, leaves = (np.count_nonzero(changed.any(axis=1) & (a.D[:, 0] == s)) for s in (0, 1))
    same = a.D[:, 0] == (leaves > joins)
    checks = list(few_clusters(a, np.where(same, first, 0)))
    if len(parts) < placebo + horizon + 1:
        checks.append(Check("did.no_placebo", "skip"))
    if partial and not horizon:
        checks.append(Check("did.launch", "warn", params={"summary": True}))
    launch = parts.pop(0, None) if partial and horizon else None
    overall = parts[horizon]
    return _result(
        panel, a, "did.switchers", _ASSUMPTIONS, "event", parts, overall, checks, level, launch
    )
