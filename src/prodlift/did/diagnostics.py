"""Diagnostics for staggered adoption and event studies."""

import warnings
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import chi2, ncx2

from ..core.checks import Check, power_check
from ..core.contracts import Panel
from ..core.effect import Effect
from ..core.errors import DataProblem, NotIdentified
from ..core.i18n import tr
from ..core.registry import method


@method(
    id="did.bacon",
    needs=Panel,
    tier="certified",
    kind="diagnostic",
    designs=("staged",),
    references=("doi:10.1016/j.jeconom.2021.03.014",),
    golden=("did_castle.cohort_first_post_year.bacon", "did_castle.cohort_one_year_earlier.bacon"),
    coverage=("test_did_diagnostics_coverage.py::test_bacon",),
)
def bacon(panel: Panel) -> pd.DataFrame:
    """Decompose unadjusted TWFE on a balanced absorbing panel.

    Goodman-Bacon (2021). Each two-by-two contrast has raw weight
    proportional to the product of cohort sizes and window lengths.
    Later versus earlier comparisons can absorb evolving treatment effects.
    Launch periods count as exposed. Warn when they are only partially exposed.

    Examples
    --------
    >>> df = pd.DataFrame(dict(i=[1,1,2,2], t=[1,2]*2, y=[0,3,0,1], g=[2,2,0,0]))
    >>> bacon(Panel(df,"i","t","y",cohort="g")).estimate.item()
    2.0
    """
    a = panel.arrays()
    if (
        not np.isfinite(a.Y).all()
        or not np.isin(a.D, [0, 1]).all()
        or np.any(a.weights != a.weights[:, :1])
        or np.any(a.D[:, 0])
    ):
        raise DataProblem(tr("did.bacon.panel"))
    if np.any(np.diff(a.D, axis=1) < 0):
        raise DataProblem(tr("did.reversal"))
    if a.launch.any():
        warnings.warn(tr("did.bacon.launch"), stacklevel=2)
    m = len(a.periods)
    starts = m - a.D.sum(axis=1).astype(int)
    groups = {}
    for k in np.unique(starts):
        use = starts == k
        w = a.weights[use, 0]
        groups[k] = (w.sum(), np.average(a.Y[use], axis=0, weights=w))
    rows = []
    for i, j in combinations(groups, 2):
        ni, yi = groups[i]
        nj, yj = groups[j]
        gap = yi - yj
        middle = gap[i:j].mean()
        mass = ni * nj * (j - i)
        kind = "treated_vs_never" if j == m else "earlier_vs_later"
        later = None if j == m else a.periods[j]
        rows.append((kind, a.periods[i], later, mass * i, middle - gap[:i].mean()))
        if j < m:
            rows.append(
                ("later_vs_earlier", later, a.periods[i], mass * (m - j), middle - gap[j:].mean())
            )
    if not rows:
        raise NotIdentified(tr("did.support"))
    result = pd.DataFrame(rows, columns=["type", "treated", "control", "weight", "estimate"])
    result["weight"] /= result.weight.sum()
    return result


@method(
    id="did.pretrend_power",
    needs=Effect,
    tier="validated",
    kind="diagnostic",
    designs=("staged",),
    references=("doi:10.1257/aeri.20210236",),
    coverage=("test_did_diagnostics_coverage.py::test_pretrend_power",),
)
def pretrend_power(effect: Effect, *, power: float = 0.5) -> Check:
    """Find a detectable linear violation for a joint Wald test (Roth, 2022).

    For Gaussian leads from a common baseline at distances d, covariance V,
    noncentrality is slope² d' inv(V) d. Bias averages drift over post horizons.
    Check power uses half the absolute effect regardless of target power.

    Examples
    --------
    >>> from prodlift.core.effect import Interval
    >>> path = pd.DataFrame(dict(event=[-2,0],att=[0,1]))
    >>> e = Effect("did.att_gt","y","ATT",Interval(1,0,2),meta={"base":"universal"},
    ...            tables={"event":path,"event_cov":pd.DataFrame(np.eye(2))})
    >>> pretrend_power(e).status
    'warn'
    """
    path = effect.tables.get("event")
    cov = effect.tables.get("event_cov")
    if (
        path is None
        or cov is None
        or effect.meta.get("base") != "universal"
        or not {"event", "att"} <= set(path)
        or cov.shape != (len(path), len(path))
        or not 0 < 1 - effect.level < power < 1
    ):
        raise DataProblem(tr("did.power.input"))
    t = path.event.to_numpy(float)
    distance = t + 1 + effect.meta.get("anticipation", 0)
    leads = distance < 0
    v = cov.to_numpy(float)[np.ix_(leads, leads)]
    y = path.att.to_numpy(float)[leads]
    if (
        not leads.any()
        or not (t >= 0).any()
        or not np.isfinite(t).all()
        or not np.isfinite(v).all()
        or not np.isfinite(y).all()
        or not np.allclose(v, v.T)
        or np.linalg.eigvalsh(v).min() <= 0
    ):
        raise NotIdentified(tr("did.power.input"))
    d = distance[leads]
    info = float(d @ np.linalg.solve(v, d))
    stat = float(y @ np.linalg.solve(v, y))
    df = len(d)
    cutoff = float(chi2.ppf(effect.level, df))
    target = brentq(lambda x: ncx2.sf(cutoff, df, x) - power, 0, 100 * (df + cutoff))
    slope = float(np.sqrt(target / info))
    horizon = float(distance[t >= 0].mean())
    half = effect.absolute.value / (2 * horizon)
    actual = float(ncx2.sf(cutoff, df, info * half**2))
    return power_check(
        "did.power",
        violated=stat > cutoff,
        power=actual,
        statistic=stat,
        threshold=cutoff,
        params={"slope": slope, "bias": slope * horizon, "target": power},
    )
