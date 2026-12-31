"""Repeated split inference for externally scored randomized observations."""

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy.special import stdtrit

from ..core.checks import Check
from ..core.contracts import CrossSection
from ..core.effect import Effect, EffectTable, Interval
from ..core.errors import invalid_field
from ..core.registry import method
from .model import UpliftModel, Vector
from .segments import ASSUMPTIONS, _binary_variance, _cells, _df, _heterogeneity, _p


def _half(y: Vector, repeats: int, rng: np.random.Generator, binary: bool) -> tuple[Vector, Vector]:
    size = len(y) // 2
    draws = np.array([rng.permutation(y)[:size] for _ in range(repeats)])
    if binary:
        return draws.mean(axis=1), _binary_variance(draws.sum(axis=1), size)
    return draws.mean(axis=1), draws.var(axis=1, ddof=1) / size


def _splits(
    cells: list[tuple[Vector, Vector]], repeats: int, seed: int, binary: bool
) -> tuple[Vector, Vector, Vector]:
    rng = np.random.default_rng(seed)
    estimates = []
    variances = []
    degrees = []
    for a, b in cells:
        control, v0 = _half(a, repeats, rng, binary)
        treated, v1 = _half(b, repeats, rng, binary)
        estimates.append(treated - control)
        variances.append(v0 + v1)
        moment = v0**2 / (len(a) // 2 - 1) + v1**2 / (len(b) // 2 - 1)
        degrees.append(_df(v0 + v1, np.zeros_like(moment) if binary else moment))
    return np.array(estimates).T, np.array(variances).T, np.array(degrees).T


def _scores(cs: CrossSection, score: ArrayLike | UpliftModel) -> tuple[Vector, tuple[Check, ...]]:
    checks: tuple[Check, ...] = ()
    if isinstance(score, UpliftModel):
        if score.overlaps(cs):
            checks = (Check("uplift.overlap", "warn"),)
        score = score.predict(cs.data)
    try:
        s = np.asarray(score, float)
    except (TypeError, ValueError) as exc:
        raise invalid_field("score") from exc
    if s.shape != (len(cs.data),) or not np.isfinite(s).all():
        raise invalid_field("score")
    return s, checks


@method(
    id="uplift.gates",
    needs=CrossSection,
    estimands=("GATE",),
    designs=("random",),
    assumptions=(*ASSUMPTIONS, "uplift.external"),
    references=(
        "doi:10.1093/biomet/38.3-4.330",
        "arXiv:1712.04802",
    ),
    tier="validated",
    coverage=(
        "test_segments.py::test_homogeneous",
        "test_segments.py::test_rare_binary",
        "test_segments.py::test_small_groups",
    ),
    inference="median_split",
)
def gates(
    cs: CrossSection,
    score: ArrayLike | UpliftModel,
    groups: int = 5,
    *,
    repeats: int = 11,
    seed: int = 0,
) -> EffectTable:
    """Estimate effects by ascending external score (arXiv:1712.04802).

    Use independent randomized observations unseen in training or selection.
    Replay with score=model. Arrays cannot be checked for leakage.
    Keep ties together at fixed ranks and resample halves by group and arm.
    For 0/1 outcomes use Laplace rates (events+1)/(n+2) only in arm variances.
    For approximately normal continuous outcomes use Welch t and F tests per split.
    Aggregate differences and 97.5% limits by median for conservative 95%
    inference. Double median p-values for zero and for equality across groups
    (meta.heterogeneity_p). Profiles describe extreme predicted groups.

    Examples
    --------
    >>> df=pd.DataFrame(dict(d=[0,1]*20,y=[0,2]*20))
    >>> gates(CrossSection(df,"y","d"),np.arange(40),2)[0].absolute.value
    2.0
    """
    if any(type(k) is not int or k < 2 for k in (groups, repeats)) or groups > len(cs.data):
        raise invalid_field("groups / repeats")
    if type(seed) is not int or seed < 0:
        raise invalid_field("seed")
    s, checks = _scores(cs, score)
    ranks = pd.Series(s).rank().to_numpy() - 0.5
    _, codes = np.unique(np.floor(groups * ranks / len(s)), return_inverse=True)
    cells = _cells(cs, codes, 4)
    if len(cells) < 2:
        raise invalid_field("score")
    profiles = pd.DataFrame(
        [cs.data.loc[codes == i, list(cs.covariates)].mean() for i in (0, len(cells) - 1)],
        index=["lowest", "highest"],
    )
    x, v, df = _splits(cells, repeats, seed, bool(cs.data[cs.outcome].isin([0, 1]).all()))
    overall, p, bounds = _median_inference(x, v, df)
    return EffectTable(
        Effect(
            "uplift.gates",
            cs.outcome,
            f"GATE[{i + 1}]",
            Interval(*map(float, row)),
            p_value=float(p[i]),
            checks=checks,
            assumptions=(*ASSUMPTIONS, "uplift.external"),
            tables={"profiles": profiles},
            inference="median_split",
            n={"rows": int((codes == i).sum())},
            meta={"index": i, "heterogeneity_p": overall},
        )
        for i, row in enumerate(bounds)
    )


def _median_inference(x: Vector, v: Vector, df: Vector) -> tuple[float, Vector, Vector]:
    overall = min(
        1.0,
        2 * float(np.median([_heterogeneity(a, b, c) for a, b, c in zip(x, v, df, strict=True)])),
    )
    p = np.minimum(1, 2 * np.median(_p(x, v, df), axis=0))
    width = -stdtrit(df, 0.0125) * np.sqrt(v)
    bounds = np.median([x, x - width, x + width], axis=1).T
    return overall, p, bounds
