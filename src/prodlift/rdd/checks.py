"""Threshold diagnostics."""

import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm

from ..core.checks import Check, power_check
from ..core.contracts import CrossSection
from ..core.errors import DataProblem, NotIdentified
from ..core.i18n import tr
from ..core.registry import method
from ._local import Array
from .sharp import sharp


def _scores(cs: CrossSection) -> Array:
    if not cs.running or not np.isfinite(cs.cutoff):
        raise DataProblem(tr("rdd.running"))
    return np.asarray(cs.data[cs.running] - cs.cutoff, dtype=np.float64)


def _slope(u: Array, count: Array) -> Array:
    """Equivalent weights for the derivative of the one-sided empirical CDF."""
    if len(u) < 4:
        raise NotIdentified(tr("rdd.support"))
    design = np.column_stack((np.ones_like(u), u, u * u))
    root = np.sqrt(count * (1 - abs(u)))
    weighted = root[:, None] * design
    if np.linalg.matrix_rank(weighted) < 3:
        raise NotIdentified(tr("rdd.support"))
    return np.asarray(np.linalg.pinv(weighted)[1] * root, dtype=np.float64)


@method(
    id="rdd.density",
    kind="diagnostic",
    needs=CrossSection,
    designs=("threshold",),
    estimands=("density",),
    assumptions=("rdd.smooth",),
    references=("arXiv:1811.11512",),
    tier="certified",
    golden=("rd_iv.rddensity_senate",),
    coverage=("test_density.py::test_density_size_power",),
)
def density(cs: CrossSection, *, h: float | None = None) -> Check:
    """Test continuity of the running density (arXiv:1811.11512).

    Fit separate triangular local quadratic empirical CDFs and difference
    their derivatives. Use a robust scale rule h=2.5*s*n^(-1/5).
    Assumes independent draws from a smooth density. Each row counts once,
    or each distinct score of a cluster when clusters are declared.
    A pass needs at least 50% power against a jump of half the density at
    the cutoff. Repeat share counts duplicates beyond the first occurrence.

    Examples
    --------
    >>> import pandas as pd
    >>> x = np.linspace(-1,1,1000)
    >>> density(CrossSection(pd.DataFrame(dict(x=x,y=x)), "y", running="x")).id
    'rdd.density'
    """
    raw = _scores(cs)
    if cs.cluster:
        raw = raw[~cs.data.duplicated([cs.cluster, str(cs.running)]).to_numpy()]
    x, count = np.unique(raw, return_counts=True)
    n = len(raw)
    if h is None:
        scale = min(np.std(raw), np.diff(np.percentile(raw, [25, 75]))[0] / 1.349)
        h = float(2.5 * scale * n ** (-0.2))
    if not np.isfinite(h) or h <= 0:
        raise DataProblem(tr("rdd.options"))
    weights = np.zeros_like(x)
    for mask, sign in [((x < 0) & (x > -h), -1), ((x >= 0) & (x < h), 1)]:
        weights[mask] = sign * _slope(x[mask] / h, count[mask].astype(float)) / h
    # Each draw contributes to every CDF ordinate at or above its score.
    # Reverse cumulative sums avoid the quadratic indicator matrix.
    contributions = np.cumsum(weights[::-1])[::-1]
    jump = float(count @ contributions / n)
    both_sides = np.cumsum(np.where(x < 0, -weights, weights)[::-1])[::-1]
    level = float(count @ both_sides / n / 2)
    se = float(np.sqrt(count @ (contributions - jump) ** 2 / (n * (n - 1))))
    if not se > 0:
        raise NotIdentified(tr("rdd.support"))
    t, z = jump / se, float(norm.isf(0.025))
    shift = level / 2 / se
    return power_check(
        "rdd.density",
        violated=abs(t) > z,
        power=float(norm.cdf(shift - z) + norm.cdf(-shift - z)),
        critical=True,
        statistic=t,
        threshold=z,
        params={
            "h": h,
            "density": level,
            "jump": jump,
            "se": se,
            "p_value": float(2 * norm.sf(abs(t))),
            "repeat_share": (n - len(x)) / n,
        },
    )


def _jump(
    cs: CrossSection, mask: NDArray[np.bool_], cutoff: float, outcome: str
) -> dict[str, float]:
    sample = CrossSection(
        cs.data.loc[mask],
        outcome,
        running=cs.running,
        cutoff=cutoff,
        cluster=cs.cluster,
        weight=cs.weight,
    )
    # Choose the window without looking at the outcome under test.
    distances = abs(_scores(sample))
    h = float(np.median(distances))
    result = sharp(sample, h=h, b=float(np.quantile(distances, 0.75)))
    if result.p_value is None:
        raise NotIdentified(tr("rdd.support"))
    return {
        "cutoff": cutoff,
        "estimate": result.absolute.value,
        "p_value": result.p_value,
        "low": result.absolute.low,
        "high": result.absolute.high,
    }


@method(
    id="rdd.placebo_cutoffs",
    kind="diagnostic",
    needs=CrossSection,
    designs=("threshold",),
    estimands=("RD",),
    assumptions=("rdd.continuity",),
    references=("doi:10.3982/ECTA11757",),
    tier="validated",
    coverage=("test_density.py::test_placebo_size_power",),
)
def placebo_cutoffs(cs: CrossSection, *, donut: float | None = None) -> Check:
    """Test smoothness at side medians and balance at the actual cutoff.

    Use sharp RD (Calonico et al., 2014) within each assignment group
    and Bonferroni across placebo and predetermined covariate jumps.
    The donut estimate excludes distances below donut (default nearest
    1%, including ties) and is descriptive only.

    Examples
    --------
    >>> import pandas as pd
    >>> x = np.linspace(-1,1,1000)
    >>> y = np.random.default_rng(0).normal(size=len(x))
    >>> cs = CrossSection(pd.DataFrame(dict(x=x,y=y)), "y", running="x")
    >>> len(placebo_cutoffs(cs).params["placebos"])
    2
    """
    x = _scores(cs)
    if donut is None:
        donut = float(np.nextafter(np.quantile(abs(x), 0.01), np.inf))
    if not np.isfinite(donut) or donut <= 0:
        raise DataProblem(tr("rdd.radius"))
    placebos = []
    for mask in (x < 0, x >= 0):
        if not mask.any():
            raise NotIdentified(tr("rdd.support"))
        placebos.append(_jump(cs, mask, cs.cutoff + float(np.median(x[mask])), cs.outcome))
    covariates = {
        name: _jump(cs, np.ones_like(x, dtype=bool), cs.cutoff, name) for name in cs.covariates
    }
    tests = [*placebos, *covariates.values()]
    p = min(1.0, len(tests) * min(row["p_value"] for row in tests))
    trimmed = _jump(cs, abs(x) >= donut, cs.cutoff, cs.outcome)
    return power_check(
        "rdd.placebo_cutoffs",
        violated=p < 0.05,
        power=None,
        statistic=p,
        threshold=0.05,
        params={"placebos": placebos, "covariates": covariates, "donut": trimmed, "radius": donut},
    )
