"""Sharp regression discontinuity."""

from typing import Literal

import numpy as np
import pandas as pd
from scipy.stats import norm

from ..core.contracts import CrossSection
from ..core.effect import Effect, Interval, decide_claim
from ..core.errors import DataProblem, NotIdentified
from ..core.i18n import tr
from ..core.registry import method
from ._local import Array, kernel_weights, side
from .bandwidth import ratio, select

_ASSUMPTIONS = ("rdd.continuity",)
Bandwidth = float | Literal["auto"]


def _bandwidth(value: Bandwidth) -> float:
    if (
        not isinstance(value, (float, int))
        or isinstance(value, bool)
        or not np.isfinite(value)
        or value <= 0
    ):
        raise DataProblem(tr("rdd.options"))
    return float(value)


def _fit(
    cs: CrossSection,
    h: float,
    b: float,
    p: int,
    kernel: str,
    inference: str,
    derivative: int = 0,
    outcome: str | None = None,
) -> tuple[Array, Array, dict[str, int]]:
    if not cs.running or not np.isfinite(cs.cutoff):
        raise DataProblem(tr("rdd.running"))
    df = cs.data
    x = df[cs.running].to_numpy(float) - cs.cutoff
    y = df[outcome or cs.outcome].to_numpy(float)
    weights = df[cs.weight].to_numpy(float) if cs.weight else np.ones_like(x)
    n = {"rows": len(x)}
    scores = np.zeros((len(x), 2))
    estimates = np.zeros(2)
    active = abs(x) <= max(h, b)
    for name, mask, sign in [("left", x < 0, -1), ("right", x >= 0, 1)]:
        idx = np.flatnonzero(mask & active)
        idx = idx[np.argsort(x[idx])]
        fit = side(x[idx], y[idx], h, b, p, kernel, inference, weights[idx], derivative)
        scores[idx] = sign * fit.scores
        estimates += sign * fit.estimates
        n[name] = int(mask.sum())
        n["effective_" + name] = fit.effective
    if inference == "cluster":
        active &= (weights * kernel_weights(x / max(h, b), kernel)) > 0
        if not cs.cluster:
            raise DataProblem(tr("rdd.cluster"))
        codes, groups = pd.factorize(df.loc[active, cs.cluster])
        g = len(groups)
        if g < 2:
            raise NotIdentified(tr("rdd.cluster"))
        n["clusters"] = g
        # Aggregate signed scores jointly for clusters crossing the cutoff.
        grouped = np.zeros((g, 2))
        np.add.at(grouped, codes, scores[active])
        # The conventional fit uses h only. Joint scores use the union
        # and the residual degrees of freedom of the higher-order fit.
        main = weights * kernel_weights(x / h, kernel) > 0
        counts = np.array([main.sum(), active.sum()])
        groups_used = np.array([df.loc[main, cs.cluster].nunique(), g])
        k = 2 * np.array([p + 1, p + 2])
        if min(groups_used) < 2 or np.any(counts <= k):
            raise NotIdentified(tr("rdd.support"))
        scores = grouped * np.sqrt(groups_used / (groups_used - 1) * (counts - 1) / (counts - k))
    return estimates, scores, n


def _permutation(coef: Array, scores: Array, level: float) -> tuple[Array, Array, float]:
    """Invert all sign permutations of symmetric cluster pseudo-values."""
    g = len(scores)
    # Flipping a subset lowers the sum iff its mean exceeds the null.
    # The empty subset always ties. Two-sided tails include both signs.
    masks = (np.arange(1, 2**g)[:, None] >> np.arange(g)) & 1
    means = coef + g * (masks @ scores) / masks.sum(axis=1)[:, None]
    ordered = np.sort(means, axis=0)
    rank = int((1 - level) * 2 ** (g - 1))
    tails = min(np.sum(means[:, -1] <= 0), np.sum(means[:, -1] >= 0))
    prob = min(1.0, float(1 + tails) / 2 ** (g - 1))
    if not rank:
        return np.full_like(coef, -np.inf), np.full_like(coef, np.inf), prob
    return ordered[rank - 1], ordered[-rank], prob


def _intervals(
    coef: Array, se: Array, scores: Array, level: float, seed: int, inference: str
) -> tuple[Array, Array, float | None, str]:
    """Calibrate both rows with the same cluster multipliers."""
    g = len(scores)
    if inference == "cluster" and g < 30:
        joint = scores[:, [0, 0, 1]]
        joint = joint - joint.mean(axis=0)
        if np.any(np.linalg.norm(joint, axis=0) == 0):
            raise NotIdentified(tr("rdd.variation"))
        if g < 6:
            return (*_permutation(coef, joint, level), "permutation")
        # Unrestricted wild bootstrap-t on linearized cluster contributions.
        # A single OLS coefficient cannot represent two different bandwidths.
        support = np.sqrt([0.5, 1.0, 1.5])
        draws = np.random.default_rng(seed).choice(np.r_[-support[::-1], support], (9999, g))
        shocks = draws[:, :, None] * joint
        delta = shocks.sum(axis=1)
        errors = np.linalg.norm(shocks - shocks.mean(axis=1, keepdims=True), axis=1) * np.sqrt(
            g / (g - 1)
        )
        stats = np.divide(abs(delta), errors, out=np.full_like(delta, np.inf), where=errors > 0)
        critical = (
            np.sort(stats, axis=0)[int(np.ceil(level * 10000)) - 1] if level <= 0.9999 else np.inf
        )
        width = critical * se
        prob = (1 + np.count_nonzero(stats[:, -1] * se[-1] >= abs(coef[-1]))) / 10000
        return coef - width, coef + width, float(prob), "wild_cluster"
    width = norm.isf((1 - level) / 2) * se
    prob_normal = float(2 * norm.sf(abs(coef[-1]) / se[-1])) if se[-1] else None
    return coef - width, coef + width, prob_normal, inference


def _sensitivity(
    cs: CrossSection,
    h: float,
    b: float,
    p: int,
    kernel: str,
    inference: str,
    values: Array,
    derivative: int,
) -> pd.DataFrame:
    """Keep the bias correction ratio fixed across the grid."""
    sensitivity = []
    for scale in (0.5, 1.0, 2.0):
        try:
            fit = (
                values
                if scale == 1
                else _fit(cs, h * scale, b * scale, p, kernel, inference, derivative)[0]
            )
            estimate = fit[1]
        except NotIdentified:
            estimate = np.nan
        sensitivity.append((scale, h * scale, b * scale, estimate))
    return pd.DataFrame(sensitivity, columns=["scale", "h", "b", "coef"]).set_index("scale")


def _validate(
    cs: CrossSection, kernel: str, inference: str, p: int, derivative: int, level: float
) -> None:
    if (
        kernel not in ("triangular", "uniform", "epanechnikov")
        or inference not in ("nn", "cluster", "hc0")
        or not isinstance(p, int)
        or isinstance(p, bool)
        or p < derivative
        or not 0 < level < 1
    ):
        raise DataProblem(tr("rdd.options"))
    if not cs.running or not np.isfinite(cs.cutoff):
        raise DataProblem(tr("rdd.running"))


@method(
    id="rdd.sharp",
    needs=CrossSection,
    estimands=("RD",),
    designs=("threshold",),
    assumptions=_ASSUMPTIONS,
    references=("doi:10.3982/ECTA11757", "arXiv:1809.00236"),
    tier="certified",
    golden=("rd_iv.rd_senate",),
    coverage=("test_sharp.py::test_sharp_null", "test_rdd.py::test_bandwidth_coverage"),
    inference="nn",
)
def sharp(
    cs: CrossSection,
    *,
    h: Bandwidth | Literal["cer"] = "auto",
    b: Bandwidth = "auto",
    kernel: str = "triangular",
    p: int = 1,
    inference: str | None = None,
    level: float = 0.95,
    seed: int = 0,
) -> Effect:
    """Estimate the right-minus-left jump at the cutoff.

    Notes
    -----
    Requires smooth potential means and no sorting at the threshold.
    Calonico, Cattaneo and Titiunik (2014), doi:10.3982/ECTA11757.
    By default select h and pilot_b by regularized plug-in MSE for the jump
    and its leading bias derivative. Set h="cer" for the coverage-error
    rule of thumb in arXiv:1809.00236, scaling h by n^(-p/((2p+3)(p+3))).
    For inference use b=h/rho with Table 1 ratios (equal widths for p>4).
    Numeric h or b overrides the corresponding automatic choice.
    The bandwidth table scales both widths together and reports corrected
    jumps. Missing estimates indicate insufficient local support.
    Subtract the fitted leading bias before computing sandwich scores.
    Influence columns are conventional and corrected, by row for nn or
    hc0 and by group for cluster (default when cs.cluster is present).

    Independent clusters use CR1. With 6–29 clusters use Webb wild
    bootstrap-t on influence scores. Below six assume symmetric cluster
    pseudo-values and invert all sign flips (unbounded at 95% confidence).

    Examples
    --------
    >>> from prodlift import sim, rdd
    >>> rdd.sharp(sim.threshold().data, h=.45, b=.75).estimand
    'RD'
    """
    return _estimate(cs, h, b, kernel, p, inference, level, seed, 0)


def _estimate(
    cs: CrossSection,
    h: Bandwidth | Literal["cer"],
    b: Bandwidth,
    kernel: str,
    p: int,
    inference: str | None,
    level: float,
    seed: int,
    derivative: int,
) -> Effect:
    name = "rdd.kink" if derivative else "rdd.sharp"
    if inference is None:
        inference = "cluster" if cs.cluster else "nn"
    _validate(cs, kernel, inference, p, derivative, level)
    pilot = None
    if h in ("auto", "cer"):
        main, pilot = select(cs, p, kernel, inference, h == "cer", derivative)
        h = main
    if b == "auto":
        b = _bandwidth(h) / ratio(p, kernel)
    h, b = _bandwidth(h), _bandwidth(b)
    values, scores, n = _fit(cs, h, b, p, kernel, inference, derivative)
    widths = _sensitivity(cs, h, b, p, kernel, inference, values, derivative)
    if pilot is not None:
        widths["pilot_b"] = pilot
    coef = values[[0, 1, 1]]
    se = np.linalg.norm(scores, axis=0)[[0, 0, 1]]
    low, high, probability, inference = _intervals(coef, se, scores, level, seed, inference)
    table = pd.DataFrame(
        {"coef": coef, "se": se, "low": low, "high": high},
        index=["conventional", "bias_corrected", "robust"],
    )
    value = float(coef[-1])
    error = float(se[-1])
    checks = cs.issues()
    return Effect(
        name,
        cs.outcome,
        "RKD" if derivative else "RD",
        Interval(value, float(low[-1]), float(high[-1])),
        se=error,
        p_value=probability,
        level=level,
        inference=inference,
        n=n,
        claim=decide_claim(name, "threshold", checks),
        checks=checks,
        assumptions=_ASSUMPTIONS
        + (("rdd.smooth_slope",) if derivative else ())
        + (("rdd.symmetry",) if inference == "permutation" else ()),
        tables={"estimates": table, "bandwidth": widths},
        influence=scores,
    )
