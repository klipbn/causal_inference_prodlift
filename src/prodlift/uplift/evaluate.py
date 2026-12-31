"""Ranking diagnostics for independent randomized test samples."""

import warnings
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import norm

from ..core.contracts import CrossSection
from ..core.effect import Interval
from ..core.errors import invalid_field
from ..core.i18n import tr
from ..core.registry import method
from .model import UpliftModel, Vector


@dataclass(frozen=True)
class Curve:
    """Prefix sizes, incremental responses and normalized areas above random."""

    n: Vector
    qini: Vector
    uplift: Vector
    qini_auc: float
    uplift_auc: float

    def summary(self, lang: str | None = None) -> str:
        """Describe the result in the requested language."""
        return tr("summary.qini", lang, area=self.area)

    @property
    def x(self) -> Vector:
        """Prefix sizes in observations, including zero, at tied score boundaries."""
        return self.n

    @property
    def y(self) -> Vector:
        """Incremental responses on the Qini curve at each prefix size."""
        return self.qini

    @property
    def area(self) -> float:
        """Dimensionless Qini area above random relative to perfect ranking.

        Both excess areas integrate response counts over observation counts.
        """
        return self.qini_auc

    @property
    def auuc(self) -> float:
        """Normalized area under the uplift curve."""
        return self.uplift_auc


def _inputs(cs: CrossSection, score: ArrayLike | UpliftModel) -> tuple[Vector, Vector, Vector]:
    if cs.cluster or cs.weight:
        raise invalid_field("cluster/weight")
    if not cs.treatment or set(cs.data[cs.treatment]) != {0, 1}:
        raise invalid_field("treatment")
    if isinstance(score, UpliftModel):
        if score.overlaps(cs):
            warnings.warn(tr("uplift.overlap"), UserWarning, stacklevel=3)
        score = score.predict(cs.data)
    try:
        s = np.asarray(score, dtype=float)
    except (TypeError, ValueError) as exc:
        raise invalid_field("score") from exc
    if s.shape != (len(cs.data),) or not np.isfinite(s).all():
        raise invalid_field("score")
    return cs.data[cs.outcome].to_numpy(float), cs.data[cs.treatment].to_numpy(float), s


def _curves(y: Vector, d: Vector, s: Vector) -> tuple[Vector, Vector, Vector]:
    order = np.argsort(-s)
    ends = np.r_[0, np.flatnonzero(np.diff(s[order])) + 1, len(s)]

    def total(v: Vector) -> Vector:
        return np.asarray(np.r_[0.0, np.cumsum(v[order])][ends], dtype=float)

    def ratio(a: Vector, b: Vector) -> Vector:
        return np.divide(a, b, out=np.zeros_like(a), where=b > 0)

    n = ends.astype(float)
    t = total(d)
    a = total(y * d)
    b = ratio(total(y * (1 - d)), n - t)
    return n, a - t * b, n * (ratio(a, t) - b)


def _area(n: Vector, v: Vector) -> float:
    return float(np.trapezoid(v, n) - n[-1] * v[-1] / 2)


@method(
    id="uplift.qini",
    tier="certified",
    needs=CrossSection,
    kind="diagnostic",
    designs=("random",),
    estimands=("Qini", "AUUC"),
    assumptions=("random_assignment", "uplift.independent"),
    references=(
        "https://www.scikit-uplift.org/en/latest/api/metrics/qini_auc_score.html",
        "https://www.scikit-uplift.org/en/latest/api/metrics/uplift_auc_score.html",
    ),
    golden=(
        "experiments.uplift_nsw_score_minus_re75.qini_auc_sklift",
        "experiments.uplift_nsw_score_minus_re75.uplift_auc_sklift",
    ),
    coverage=("test_rate.py::test_constant",),
)
def qini(cs: CrossSection, score: ArrayLike | UpliftModel) -> Curve:
    """Compare binary responses using Radcliffe (2007) and scikit-uplift areas.

    Each tied prefix contributes treated count (Qini) or size (uplift)
    times the response-rate difference. Empty arms have zero response rate.
    Divide excess area above random by its perfect-ranking counterpart.
    Use fresh rows excluded from fitting and selection. Only model inputs
    allow detection of training overlap. Arrays are positional.

    Examples
    --------
    >>> import pandas as pd
    >>> cs = CrossSection(pd.DataFrame(dict(y=[1,0,0,1],d=[1,0,1,0])), "y","d")
    >>> qini(cs,[1,0,0,-1]).qini_auc
    1.0
    """
    y, d, s = _inputs(cs, score)
    if not np.isin(y, [0, 1]).all():
        raise invalid_field("outcome")
    n, q, u = _curves(y, d, s)
    nq, pq, _ = _curves(y, d, y * (2 * d - 1))
    # The smaller adverse group determines the intermediate ideal split.
    split = y if np.sum(y * (1 - d)) > np.sum(d * (1 - y)) else d
    nu, _, pu = _curves(y, d, 2.0 * (y == d) + split)
    aq, au = _area(nq, pq), _area(nu, pu)
    if aq == 0 or au == 0:
        raise invalid_field("outcome")
    return Curve(n, q, u, _area(n, q) / aq, _area(n, u) / au)


def _weights(n: int, kind: str) -> Vector:
    ranks = np.arange(1, n + 1, dtype=float)
    if kind == "autoc":
        return np.asarray(np.cumsum(1 / ranks[::-1])[::-1] - 1, dtype=float)
    return ((n + 1) / 2 - ranks) / n


def _estimate(s: Vector, gamma: Vector, kind: str, draws: int, seed: int) -> tuple[float, float]:
    order = np.argsort(-s)
    g = gamma[order]
    n = len(g)
    starts = np.r_[0, np.flatnonzero(np.diff(s[order])) + 1]
    tied = len(starts) < n

    def statistic(mask: NDArray[np.bool_], size: int) -> Vector:
        weights = _weights(size, kind)
        if not tied:
            return np.asarray(
                np.mean(np.broadcast_to(g, mask.shape)[mask].reshape(-1, size) * weights, axis=1),
                dtype=np.float64,
            )
        # Average rank weights within each tie, recomputing its size on every draw.
        counts = np.add.reduceat(mask, starts, axis=1)
        sums = np.add.reduceat(mask * g, starts, axis=1)
        cumulative = np.r_[0.0, weights.cumsum(axis=0)][counts.cumsum(axis=1)]
        mass = np.diff(cumulative, axis=1, prepend=0.0)
        return np.asarray(np.sum(mass * sums / np.maximum(counts, 1), axis=1) / size, dtype=float)

    value = float(statistic(np.ones((1, n), bool), n)[0])
    rng = np.random.default_rng(seed)
    half = n // 2
    batch = max(1, 500000 // n)
    estimates = []
    for i in range(0, draws, batch):
        keys = rng.random((min(batch, draws - i), n))
        mask = np.zeros_like(keys, dtype=bool)
        np.put_along_axis(mask, np.argpartition(keys, half, axis=1)[:, :half], True, axis=1)
        estimates.append(statistic(mask, half))
    return value, float(np.std(np.concatenate(estimates), ddof=1))


@method(
    id="uplift.rate",
    tier="validated",
    needs=CrossSection,
    kind="diagnostic",
    designs=("random",),
    estimands=("AUTOC", "Qini"),
    assumptions=("random_assignment", "uplift.independent"),
    references=("arXiv:2111.07966",),
    coverage=("test_rate.py::test_constant",),
    inference="half-sample bootstrap",
)
def rate(
    cs: CrossSection,
    score: ArrayLike | UpliftModel,
    kind: str = "autoc",
    *,
    seed: int = 0,
    draws: int = 300,
) -> Interval:
    """Estimate rank-weighted treatment effects and a 95% normal interval.

    Following arXiv:2111.07966, average top-k effects minus the overall
    effect with weights 1 or k/n. Use centered inverse-probability scores
    under constant randomized assignment and half-sample bootstrap SE.
    Independent rows must be held out from training and selection. Pass
    a model to check training overlap or positional scores of known origin.

    Examples
    --------
    >>> import pandas as pd
    >>> cs = CrossSection(pd.DataFrame(dict(y=[1,0,0,1],d=[1,0,1,0])), "y","d")
    >>> rate(cs,[1,1,0,0],"qini").value
    0.25
    """
    y, d, s = _inputs(cs, score)
    if kind not in ("autoc", "qini"):
        raise invalid_field("kind")
    if not isinstance(draws, int) or draws < 2:
        raise invalid_field("draws")
    if min(d.sum(), len(d) - d.sum()) < 2:
        raise invalid_field("treatment")
    if np.all(s == s[0]):
        return Interval(0.0, 0.0, 0.0)
    p = d.mean()
    gamma = (y - y.mean()) * (d - p) / (p * (1 - p))
    value, se = _estimate(s, gamma, kind, draws, seed)
    margin = float(norm.ppf(0.975)) * se
    return Interval(value, value - margin, value + margin)
