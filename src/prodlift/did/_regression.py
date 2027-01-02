"""Fixed design contrasts and joint unit scores for regression DiD."""

import warnings
from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.stats import t as student

from ..core.checks import Check
from ..core.contracts import Panel
from ..core.effect import Effect, Interval, decide_claim
from ..core.errors import DataProblem, NotIdentified
from ..core.i18n import tr
from ..stats.delta import relative
from ..stats.linear import ols
from ._cells import Float, cluster_sums
from ._few import few_clusters
from .aggregate import Codes, cluster_df
from .att_gt import _ASSUMPTIONS


def sample(
    panel: Panel, level: float, pre: int = 1, post: int = 0, *, partial: bool = False
) -> tuple[Codes, Codes, Codes, Float, Float]:
    """Index observed cells. Partially exposed launch cells enter only on request."""
    if not 0 < level < 1 or type(pre) != int or type(post) != int or pre < 1 or post < 0:
        raise DataProblem(tr("did.options"))
    a = panel.arrays()
    if a.cohort is None:
        raise NotIdentified(tr("did.reversal"))
    g = np.searchsorted(a.periods.astype(object), a.cohort.astype(object))
    i, t = np.where(np.isfinite(a.Y) & (a.weights > 0) & (partial | ~a.launch))
    if not np.any(t >= g[i]) or np.any(g == 0):
        raise NotIdentified(tr("did.support"))
    return i, t, g[i], a.Y[i, t], a.weights[i, t]


def horizons(panel: Panel, pre: int, post: int, partial: bool) -> Codes:
    """List event times around the base period, leaving out a partial launch."""
    events = np.delete(np.arange(-pre, post + 1), pre - 1)
    if panel.cohort_meaning == "includes_launch" and not partial:
        events = events[events != 0]
    return events


def separate(panel: Panel, fit: Callable[[bool], Effect]) -> Effect:
    """Estimate full periods alone and tabulate the launch period beside them.

    Launch cells mix exposed and unexposed days. They would also shift unit
    effects and residuals, so the headline never comes from a fit using them.
    """
    effect = fit(False)
    if panel.cohort_meaning != "includes_launch":
        return effect
    path = fit(True).tables["event"]
    launch = path.loc[path.event == 0].reset_index(drop=True)
    return replace(effect, tables={**effect.tables, "launch": launch})


def regress(
    panel: Panel, i: Codes, y: Float, x: Float, w: Float, fe: tuple[Codes, ...], contrast: Float
) -> tuple[Float, Float]:
    a = panel.arrays()
    names = [str(j) for j in range(x.shape[1])]
    fit = ols(y, x, weights=w, absorb=fe, cluster=a.clusters[i], vcov="cluster", names=names)
    if len(fit.retained_names) != len(names):
        raise NotIdentified(tr("did.support"))
    c = contrast[[names.index(name) for name in fit.retained_names]]
    scores = np.zeros((len(a.Y), c.shape[1]))
    np.add.at(scores, i, fit.influence @ c)
    n = len(i)
    return fit.coef @ c, scores * len(scores) * np.sqrt(
        (fit.df + 1) / fit.df * (n - 1) / (n - fit.k)
    )


def _ratio(
    value: float,
    base: tuple[float, Float] | None,
    score: Float,
    codes: Codes,
    level: float,
    checks: list[Check],
) -> Interval | None:
    ratio = None
    if base is not None:
        f = np.column_stack((score, cluster_sums(base[1], codes)))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            r = relative(value, base[0], f.T @ f, level=level, df=cluster_df(len(score)))
        if r is None:
            checks.append(Check("stats.unbounded", "warn"))
        else:
            ratio = Interval(*r)
    return ratio


def result(
    panel: Panel,
    name: str,
    level: float,
    events: Codes,
    att: Float,
    phi: Float,
    mass: Float,
    base: tuple[float, Float] | None = None,
    overall: tuple[float, Float] | None = None,
) -> Effect:
    a = panel.arrays()
    codes, labels = pd.factorize(a.clusters)
    weights = np.where(events >= 0, mass, 0.0)
    if not weights.sum():
        raise NotIdentified(tr("did.support"))
    weights /= weights.sum()
    value = float(att @ weights)
    joint = cluster_sums(phi, codes)
    se = float(np.linalg.norm(joint @ weights))
    if overall is not None:
        value = float(overall[0])
        se = float(np.linalg.norm(cluster_sums(overall[1], codes)))
    df = cluster_df(len(labels))
    q = student.ppf((1 + level) / 2, df)
    s = np.linalg.norm(joint, axis=0)
    path = pd.DataFrame(
        {"event": events, "att": att, "se": s, "low": att - q * s, "high": att + q * s}
    )
    checks = list(panel.issues())
    if a.cohort is not None:
        # Pooled slopes weigh periods by precision and share one treated mean.
        onset = np.searchsorted(a.periods.astype(object), a.cohort.astype(object))
        few = few_clusters(
            a,
            onset,
            by_cohort=name not in ("twfe", "lp"),
            precision=name in ("twfe", "lp", "stacked"),
            never=name == "interaction_weighted",
        )
        checks.extend(few)
    if name == "twfe":
        checks.append(Check("did.bacon.warning", "warn"))
    ratio = _ratio(value, base, joint @ weights, codes, level, checks)
    method = "did." + name
    return Effect(
        method,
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
            "clusters": len(labels),
            "rows": len(panel.data),
        },
        checks=tuple(checks),
        claim=decide_claim(method, "staged", tuple(checks)),
        assumptions=_ASSUMPTIONS,
        tables={"event": path, "event_cov": pd.DataFrame(joint.T @ joint)},
        influence=phi,
        relative=ratio,
        observed=None if base is None else value + base[0],
        counterfactual=None if base is None else base[0],
        meta={"base": "universal", "fingerprint": panel.fingerprint()},
    )


def cells(panel: Panel, level: float, iw: bool, partial: bool) -> Effect:
    i, t, g, y, w = sample(panel, level, partial=partial)
    m = len(panel.arrays().periods)
    use = (g < m) & (t != g - 1) if iw else t >= g
    if not np.any(g == m):
        raise NotIdentified(tr("did.support"))
    starts, dates = np.unique([g[use], t[use]], axis=1)
    x = ((g[:, None] == starts) & (t[:, None] == dates)).astype(float)
    events = np.unique(dates - starts)
    c = (dates - starts)[:, None] == events
    mass = (w @ x)[:, None] * c
    att, phi = regress(panel, i, y, x, w, (i, t), mass / mass.sum(0))
    return result(
        panel, "interaction_weighted" if iw else "etwfe", level, events, att, phi, mass.sum(0)
    )
