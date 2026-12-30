"""Heterogeneity in independent randomized strata."""

import numpy as np
import pandas as pd
from scipy.special import chdtrc, ndtr, ndtri

from ..core.contracts import CrossSection
from ..core.effect import Effect, EffectTable, Interval
from ..core.errors import invalid_field
from ..core.registry import method
from ..stats.multiplicity import adjust as correct
from .model import Vector

ASSUMPTIONS = ("uplift.random_groups", "obs.positivity")


def _cells(cs: CrossSection, codes: np.ndarray, minimum: int) -> list[tuple[Vector, Vector]]:
    if not cs.treatment or cs.weight or cs.cluster:
        raise invalid_field("treatment / weight / cluster")
    d = cs.data[cs.treatment].to_numpy()
    y = cs.data[cs.outcome].to_numpy(float)
    if not np.isin(d, [0, 1]).all() or not np.isfinite(y).all():
        raise invalid_field("treatment / outcome")
    cells = []
    for group in np.unique(codes):
        mask = codes == group
        pair = (y[mask & (d == 0)], y[mask & (d == 1)])
        if min(map(len, pair)) < minimum:
            raise invalid_field("group size")
        cells.append(pair)
    return cells


def _binary_variance(count: Vector, size: Vector | int) -> Vector:
    # No observed events does not imply a known risk of zero.
    rate = (count + 1) / (size + 2)
    return rate * (1 - rate) / size


def _heterogeneity(x: Vector, v: Vector) -> float:
    # A noiseless cell fixes the common effect under the null.
    fixed = x[v == 0]
    if fixed.size:
        if np.ptp(fixed) > 0:
            return 0.0
        use = v > 0
        if not use.any():
            return 1.0
        return float(chdtrc(use.sum(), np.sum((x[use] - fixed[0]) ** 2 / v[use])))
    center = np.average(x, weights=1 / v)
    return float(chdtrc(len(x) - 1, np.sum((x - center) ** 2 / v)))


def _p(x: Vector, v: Vector) -> Vector:
    z = np.divide(abs(x), np.sqrt(v), out=np.where(x == 0, 0.0, np.inf), where=v > 0)
    return np.asarray(2 * ndtr(-z), dtype=float)


def _pool(x: Vector, v: Vector) -> tuple[Vector, Vector]:
    # Random effects with a moment estimate of between-group variance.
    tau = max(0.0, float(x.var(ddof=1) - v.mean()))
    if tau == 0 and (v == 0).any():
        return np.where(v == 0, x, x[v == 0].mean()), np.zeros_like(v)
    w = 1 / (tau + v)
    keep = tau * w
    return x * keep + (1 - keep) * np.average(x, weights=w), keep * v + (1 - keep) ** 2 / w.sum()


def _contrasts(
    data: CrossSection, codes: np.ndarray
) -> tuple[Vector, Vector, Vector, Vector, Vector]:
    cells = _cells(data, codes, 2)
    x = np.array([b.mean() - a.mean() for a, b in cells])
    if data.data[data.outcome].isin([0, 1]).all():
        sizes = np.array([[len(a), len(b)] for a, b in cells])
        counts = np.array([[a.sum(), b.sum()] for a, b in cells])
        v = _binary_variance(counts, sizes).sum(axis=1)
    else:
        v = np.array([a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b) for a, b in cells])
    n = np.array([len(a) + len(b) for a, b in cells], float)
    rest = n.sum() - n
    diff = x - (n @ x - n * x) / rest
    variance = v + np.maximum(0, n**2 @ v - n**2 * v) / rest**2
    return x, v, n, diff, variance


@method(
    id="uplift.segments",
    needs=CrossSection,
    estimands=("GATE",),
    designs=("random",),
    assumptions=(*ASSUMPTIONS, "uplift.exchangeable"),
    references=("doi:10.1111/j.2517-6161.1995.tb02031.x", "doi:10.1145/3219819.3219905"),
    tier="validated",
    coverage=("test_segments.py::test_homogeneous", "test_segments.py::test_rare_binary"),
    inference="normal",
)
def segments(data: CrossSection, by: str, shrink: bool = True, adjust: str = "bh") -> EffectTable:
    """Compare prespecified disjoint randomized strata.

    Use independent units and binary assignment within each stratum. Cochran's
    Q tests equality. For 0/1 outcomes use Laplace rates p=(events+1)/(n+2)
    in arm variances p(1-p)/n only, retaining observed risk differences.
    Each raw difference is compared with the size-weighted
    rest (meta.adjusted_p, BH, BY or Holm). special requires both tests at 5%.
    Use Holm for familywise control. Optional normal-normal pooling assumes
    exchangeability, tau²=max(0, sample variance minus mean sampling variance).
    Posterior intervals condition on estimated tau². p_value tests zero before shrinkage with multiplicity correction.

    Examples
    --------
    >>> df=pd.DataFrame(dict(g=[0]*4+[1]*4,d=[0,0,1,1]*2,y=[0,2,1,3]*2))
    >>> len(segments(CrossSection(df,"y","d"),"g"))
    2
    """
    if not isinstance(by, str) or by not in data.data or by in (data.treatment, data.outcome):
        raise invalid_field("by")
    codes, labels = pd.factorize(data.data[by])
    if len(labels) < 2 or (codes < 0).any() or not isinstance(shrink, bool):
        raise invalid_field("by / shrink")
    x, v, n, diff, variance = _contrasts(data, codes)
    zero = correct(_p(x, v), adjust)
    adjusted = correct(_p(diff, variance), adjust)
    overall = _heterogeneity(x, v)
    values, var = _pool(x, v) if shrink else (x, v)
    result = []
    for i, label in enumerate(labels):
        se = float(np.sqrt(var[i]))
        width = -ndtri(0.025) * se
        value = float(values[i])
        result.append(
            Effect(
                "uplift.segments",
                data.outcome,
                f"GATE[{by}={label}]",
                Interval(value, value - width, value + width),
                se=se,
                p_value=float(zero[i]),
                inference="empirical_bayes" if shrink else "normal",
                n={"rows": int(n[i])},
                assumptions=(*ASSUMPTIONS, "uplift.exchangeable") if shrink else ASSUMPTIONS,
                meta={
                    "index": i,
                    "group": str(label),
                    "raw": float(x[i]),
                    "raw_se": float(np.sqrt(v[i])),
                    "heterogeneity_p": overall,
                    "adjusted_p": float(adjusted[i]),
                    "special": bool(overall < 0.05 and adjusted[i] < 0.05),
                },
            )
        )
    return EffectTable(result)
