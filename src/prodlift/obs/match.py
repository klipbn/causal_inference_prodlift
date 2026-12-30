"""Fixed-neighbor matching with replacement."""

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from ..core.checks import Check
from ..core.contracts import CrossSection
from ..core.effect import Effect
from ..core.errors import NotIdentified, diagnostic, invalid_field
from ..core.registry import method
from ..stats.logit import fit
from ._overlap import diagnose, make_effect

_F = NDArray[np.float64]
_I = NDArray[np.intp]
_ASSUMPTIONS = ("obs.match_assumption",)


def _coordinates(cs: CrossSection, metric: str, estimand: str) -> tuple[_I, _F, _F, _F | None]:
    if not cs.treatment or not cs.data[cs.treatment].isin([0, 1]).all():
        raise invalid_field("treatment")
    if not cs.covariates or cs.cluster or cs.weight:
        raise invalid_field("covariates, cluster, weight")
    d = cs.data[cs.treatment].to_numpy(np.intp)
    if np.unique(d).size < 2:
        raise NotIdentified(diagnostic("obs.no_pairs"))
    x = cs.data[list(cs.covariates)].to_numpy(float)
    sd = x.std(axis=0)
    x = (x - x.mean(axis=0)) / np.where(sd > 0, sd, 1)
    design = np.column_stack((np.ones(len(x)), x))
    p = None
    if metric == "propensity" or estimand == "ATO":
        p = fit(d, design, l2=1e-6).predict(design)
    if metric == "propensity" and p is not None:
        return d, design, p[:, None], p
    if metric != "mahalanobis":
        raise invalid_field("metric")
    # Whitening with a pseudoinverse keeps redundant baseline features harmless.
    values, v = np.linalg.eigh(x.T @ x / (len(x) - 1))
    keep = values > values.max() * np.finfo(float).eps * max(x.shape)
    z = x @ (v[:, keep] / np.sqrt(values[keep])) if keep.any() else np.zeros((len(x), 1))
    return d, design, z, p


def _pairs(
    cs: CrossSection,
    d: _I,
    z: _F,
    exact: tuple[str, ...],
    neighbors: int,
    caliper: float | None,
    att: bool,
) -> pd.DataFrame:
    if set(exact) - set(cs.covariates):
        raise invalid_field("exact")
    if not isinstance(neighbors, int) or neighbors < 1:
        raise invalid_field("neighbors")
    if caliper is not None and (not np.isfinite(caliper) or caliper < 0):
        raise invalid_field("caliper")
    groups = (
        cs.data.groupby(list(exact), sort=False).indices.values() if exact else [np.arange(len(d))]
    )
    targets = []
    donors = []
    distances = []
    for rows in groups:
        for arm in (1,) if att else (1, 0):
            a = rows[d[rows] == arm]
            b = rows[d[rows] != arm]
            if not len(a) or len(b) < neighbors:
                continue
            dist, index = cKDTree(z[b]).query(z[a], k=list(range(1, neighbors + 1)))
            ok = dist[:, -1] <= (np.inf if caliper is None else caliper)
            targets.append(np.repeat(a[ok], neighbors))
            donors.append(b[index[ok].ravel()])
            distances.append(dist[ok].ravel())
    if not targets or not any(map(len, targets)):
        raise NotIdentified(diagnostic("obs.no_pairs"))
    i, j = np.concatenate(targets), np.concatenate(donors)
    return pd.DataFrame(
        {
            "target": i,
            "donor": j,
            "treated": np.where(d[i], i, j),
            "control": np.where(d[i], j, i),
            "distance": np.concatenate(distances),
        }
    )


def _variance(z: _F, y: _F) -> _F:
    # Exclude self even when there are more exact ties than returned neighbors.
    k = min(3, len(y) - 1)
    if not k:
        raise NotIdentified(diagnostic("obs.match_small"))
    _, idx = cKDTree(z).query(z, k=k + 1)
    own = idx[:, :k] == np.arange(len(y))[:, None]
    others = np.where(own, idx[:, k:], idx[:, :k])
    return np.asarray(k / (k + 1) * (y - y[others].mean(axis=1)) ** 2, dtype=float)


def _estimate(
    cs: CrossSection,
    d: _I,
    x: _F,
    z: _F,
    p: _F | None,
    pairs: pd.DataFrame,
    estimand: str,
    neighbors: int,
    bias_adjust: bool,
    level: float,
) -> Effect:
    y = cs.data[cs.outcome].to_numpy(float)
    i, j = pairs.target.to_numpy(), pairs.donor.to_numpy()
    w = np.ones(len(i))
    if estimand == "ATO" and p is not None:
        w = p[i] * (1 - p[i])
    if not w.sum():
        raise NotIdentified(diagnostic("obs.no_pairs"))
    w /= w.sum()
    pairs["weight"] = w
    usage = np.bincount(i, w, len(d)) + np.bincount(j, w, len(d))
    donor = y[j].copy()
    variance = 0.0
    for arm in (0, 1):
        mask = d == arm
        residual = y[mask]
        if bias_adjust:
            beta, _, rank, _ = np.linalg.lstsq(x[mask], residual, rcond=None)
            take = d[j] == arm
            donor[take] += (x[i[take]] - x[j[take]]) @ beta
            if mask.sum() > rank:
                residual = residual - x[mask] @ beta
        variance += float(usage[mask] ** 2 @ _variance(z[mask], residual))
    estimate = float(w @ ((2 * d[i] - 1) * (y[i] - donor)))
    excluded = 1 - len(i) / neighbors / (d.sum() if estimand == "ATT" else len(d))
    checks = (Check("obs.unmatched", "warn", False, float(excluded)),) if excluded else ()
    return make_effect(
        cs,
        diagnose(cs, weights=usage, propensity=p),
        method="obs.match",
        estimand=estimand + " (matched)" if excluded else estimand,
        estimate=estimate,
        se=variance**0.5,
        level=level,
        inference="abadie_imbens",
        checks=checks,
        tables={
            "pairs": pairs,
            "differences": pd.DataFrame({"difference": y[pairs.treated] - y[pairs.control]}),
        },
        meta={"unmatched_fraction": float(excluded)},
        assumptions=_ASSUMPTIONS,
    )


@method(
    id="obs.match",
    needs=CrossSection,
    estimands=("ATE", "ATT", "ATO"),
    designs=("self_selected",),
    assumptions=_ASSUMPTIONS,
    references=("doi:10.1111/j.1468-0262.2006.00655.x", "doi:10.1198/jbes.2009.07333"),
    inference="abadie_imbens",
    tier="validated",
    coverage=("test_match.py::test_three_features",),
)
def match(
    cs: CrossSection,
    *,
    estimand: str = "ATE",
    metric: str = "mahalanobis",
    neighbors: int = 1,
    exact: tuple[str, ...] = (),
    caliper: float | None = None,
    bias_adjust: bool = True,
    mode: str = "estimate",
    level: float = 0.95,
    seed: int = 0,
) -> Effect | pd.DataFrame:
    """Match independent observations on baseline covariates with replacement.

    Requires overlap, conditional exchangeability and smooth outcome regressions.
    Use Mahalanobis distance or metric="propensity" for absolute probability
    gaps. Each target needs all neighbors within caliper and its exact stratum.
    ATE uses both directions, ATT targets treated units, ATO weights both by
    e(X)(1-e(X)). Row numbers refer to cs.data. Design returns pilot-to-control
    pairs only and ignores the required outcome column (use a constant).

    Abadie and Imbens (2006, 2011) adjust donor outcomes by the fitted
    within-arm linear mean difference. Conditional variance given the design
    sums squared total unit weights times local same-arm variance estimates.
    This fixes the fitted scores and target mix. It excludes uncertainty from
    estimating the propensity and population heterogeneity.

    Examples
    --------
    >>> df = pd.DataFrame(dict(x=[0,1,2], d=[0,0,1], y=[0]*3))
    >>> cs = CrossSection(df, "y", "d", ("x",))
    >>> match(cs, mode="design").control.tolist()
    [1]
    """
    if mode not in ("estimate", "design") or estimand not in ("ATT", "ATE", "ATO"):
        raise invalid_field("mode, estimand")
    d, x, z, p = _coordinates(cs, metric, estimand)
    pairs = _pairs(cs, d, z, exact, neighbors, caliper, mode == "design" or estimand == "ATT")
    if mode == "design":
        pairs["weight"] = 1 / len(pairs)
        return pairs
    return _estimate(cs, d, x, z, p, pairs, estimand, neighbors, bias_adjust, level)
