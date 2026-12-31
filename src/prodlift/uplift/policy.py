"""Held-out welfare contrasts for binary treatment policies."""

import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy.special import ndtri

from ..core.contracts import CrossSection
from ..core.effect import Interval
from ..core.errors import invalid_field
from ..core.i18n import tr
from ..core.registry import method
from .learner import learner
from .model import UpliftModel, Vector

Predict = Callable[[Vector], Vector]


@dataclass(frozen=True)
class _Node:
    mean: float
    gain: float
    column: int = 0
    cut: float = 0
    children: tuple["_Node", "_Node"] | None = None

    def predict(self, x: Vector) -> Vector:
        if self.children is None:
            return np.full(len(x), self.mean)
        left, right = self.children
        return np.where(x[:, self.column] <= self.cut, left.predict(x), right.predict(x))

    def describe(self, names: tuple[str, ...], lang: str | None) -> str:
        if self.children is None:
            return tr("policy.yes" if self.mean > 0 else "policy.no", lang, net=self.mean)
        left, right = self.children
        return tr(
            "policy.split",
            lang,
            name=names[self.column],
            cut=self.cut,
            left=left.describe(names, lang),
            right=right.describe(names, lang),
        )


def _hurdles(net: Vector, quantiles: list[float]) -> Vector:
    """Separate a tied budget boundary from both cheaper and better groups."""
    levels = np.unique(net)
    cuts = [0.0]
    for cut in np.quantile(net, quantiles):
        i = int(np.searchsorted(levels, cut))
        if levels[i] != cut:
            cuts.append(float(cut))
            continue
        # At the boundary itself the tied group contributes zero split gain.
        for j in (i - 1, i + 1):
            if 0 <= j < len(levels):
                cuts.append(float(0.5 * cut + 0.5 * levels[j]))
    return np.unique(np.maximum(0.0, cuts))


def _split(mean: float, j: int, lo: float, hi: float, left: _Node, right: _Node) -> _Node:
    # Nearest observed feature value, preferring higher benefit at equal distance.
    cut = 0.5 * lo + 0.5 * hi
    if right.mean > left.mean:
        cut = float(np.nextafter(cut, lo))
    cut = max(lo, min(cut, float(np.nextafter(hi, lo))))
    return _Node(mean, left.gain + right.gain, j, cut, (left, right))


def _leaf(net: Vector, hurdle: Vector) -> _Node:
    gain = np.maximum(0, net.sum() - hurdle * len(net)).sum()
    return _Node(float(net.mean()), float(gain))


def _tree(x: Vector, net: Vector, hurdle: Vector, depth: int = 2) -> _Node:
    """Look ahead one split on both sides of every distinct root boundary."""
    best = _leaf(net, hurdle)
    ceiling = float(np.maximum(0, net[:, None] - hurdle).sum())
    if best.gain >= ceiling or not np.any((np.min(net) <= hurdle) & (hurdle < np.max(net))):
        return best
    for j, col in enumerate(x.T):
        order = np.argsort(col, kind="stable")
        levels = col[order]
        k = np.flatnonzero(levels[:-1] < levels[1:]) + 1
        if not len(k):
            continue
        # Prefix sums evaluate every stump at once. Try the strongest stump
        # first so a perfect partition can terminate the root search early.
        sums = np.cumsum(net[order])
        left_gain = np.maximum(0, sums[k - 1, None] - k[:, None] * hurdle)
        right_gain = np.maximum(0, sums[-1] - sums[k - 1, None] - (len(net) - k[:, None]) * hurdle)
        gains = (left_gain + right_gain).sum(axis=1)
        first = int(gains.argmax())
        if depth == 1 and gains[first] <= best.gain + 1e-12 * abs(best.gain):
            continue
        k[0], k[first] = k[first], k[0]
        for i in k[:1] if depth == 1 else k:
            a, b = order[:i], order[i:]
            if depth == 1:
                left, right = _leaf(net[a], hurdle), _leaf(net[b], hurdle)
            else:
                left = _tree(x[a], net[a], hurdle, 1)
                right = _tree(x[b], net[b], hurdle, 1)
            if left.gain + right.gain > best.gain + 1e-12 * abs(best.gain):
                best = _split(best.mean, j, float(levels[i - 1]), float(levels[i]), left, right)
                if best.gain >= ceiling:
                    return best
    return best


def _matrix(X: ArrayLike | pd.DataFrame, names: tuple[str, ...]) -> Vector:
    try:
        x = np.asarray(X[list(names)] if isinstance(X, pd.DataFrame) else X, dtype=float)
    except (ValueError, TypeError, KeyError) as exc:
        raise invalid_field("X") from exc
    if x.ndim != 2 or x.shape[1] != len(names) or not np.isfinite(x).all():
        raise invalid_field("X")
    return x


@dataclass(frozen=True)
class _Replay:
    x: Vector
    net: Vector
    rows: NDArray[np.intp]

    def __call__(self, batch: Vector) -> Vector | None:
        if np.array_equal(batch, self.x):
            return self.net
        if len(batch) == len(self.rows) and np.array_equal(batch, self.x[self.rows]):
            return self.net[self.rows]
        return None


Ranking = Predict | _Replay | None


def _net(score: ArrayLike, n: int, unit: float, price: float) -> Vector:
    out: Vector = np.asarray(score, dtype=float) * unit - price
    if out.shape != (n,) or not np.isfinite(out).all():
        raise invalid_field("score")
    return out


def _assign(net: Vector, limit: int | None, x: Vector, ranking: Ranking) -> NDArray[np.bool_]:
    mask = net > 0
    priority = ranking(x) if ranking is not None else None
    if priority is not None:
        mask &= priority > 0
    if limit is not None and mask.sum() > limit:
        if priority is None and ranking is not None:
            raise invalid_field("assign(X, score=...)")
        benefit = net if priority is None else priority
        eligible = np.flatnonzero(mask)
        order = eligible[np.argsort(-benefit[eligible], kind="stable")]
        mask[order[limit:]] = False
    return mask


@dataclass(frozen=True)
class Policy:
    """Per-person gains versus none and all, and total spend on evaluation_rows."""

    value: dict[str, Interval]
    share: float
    cost: float
    evaluation_rows: NDArray[np.intp]
    _names: tuple[str, ...]
    _predict: Predict = field(repr=False)
    _limit: int | None
    _tree: _Node | None
    _overlap: bool
    _unit: float
    _price: float
    _ranking: Ranking

    def assign(
        self, X: ArrayLike | pd.DataFrame, *, score: ArrayLike | None = None
    ) -> NDArray[np.bool_]:
        """Apply the batch cap. For vector-ranked trees supply independent CATEs
        in row order for new batches. Omission replays exact ordered feature
        matrices, so pass score explicitly for indistinguishable new rows.
        """
        x = _matrix(X, self._names)
        ranking = self._ranking
        if score is not None:
            if not isinstance(ranking, _Replay):
                raise invalid_field("score")
            priority = _net(score, len(x), self._unit, self._price)

            def supplied(_: Vector) -> Vector:
                return priority

            ranking = supplied
        return _assign(self._predict(x), self._limit, x, ranking)

    def _rules(self, lang: str | None) -> str:
        rule = (
            self._tree.describe(self._names, lang)
            if self._tree
            else tr("policy.threshold", lang, unit=self._unit, price=self._price)
        )
        if self._ranking is not None:
            rule += " " + tr("policy.positive", lang)
            if isinstance(self._ranking, _Replay):
                rule += " " + tr("policy.vector", lang)
        if self._limit is not None:
            key = "policy.limit" if self._ranking is None else "policy.predicted"
            rule += " " + tr(key, lang, n=self._limit)
        return rule

    @property
    def rules(self) -> str:
        """Render deployable rules in the current language."""
        return self._rules(None)

    def summary(self, lang: str | None = None) -> str:
        """Report evidence against universal treatment first."""
        better = self.value["all"].low > 0 and not self._overlap
        lines = [tr("policy.better" if better else "policy.unclear", lang)]
        if self._overlap:
            lines.append(tr("policy.overlap", lang))
        lines.extend(
            [self._rules(lang), tr("policy.spend", lang, share=self.share, cost=self.cost)]
        )
        for key, v in self.value.items():
            lines.append(tr("policy." + key, lang, gain=v.value, low=v.low, high=v.high))
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()


def _interval(z: Vector) -> Interval:
    center = float(z.mean())
    radius = float(ndtri(0.975) * z.std(ddof=1) / np.sqrt(len(z)))
    return Interval(center, center - radius, center + radius)


def _predictor(
    cs: CrossSection, x: Vector, score: UpliftModel | ArrayLike | Predict, value: float, cost: float
) -> Predict:
    if isinstance(score, UpliftModel):

        def forecast(z: Vector) -> Vector:
            return score.predict(pd.DataFrame(z, columns=cs.covariates))
    elif callable(score):

        def forecast(z: Vector) -> Vector:
            return np.asarray(score(z), dtype=float)
    else:
        fixed = np.array(score, dtype=float, copy=True)

        def forecast(z: Vector) -> Vector:
            if not np.array_equal(z, x):
                raise invalid_field("X, score")
            return fixed

    def net(z: Vector) -> Vector:
        return _net(forecast(z), len(z), value, cost)

    return net


def _capacity(
    cs: CrossSection, kind: str, value: float, cost: float, budget: float | None
) -> int | None:
    if kind not in ("threshold", "tree") or cs.weight or cs.cluster:
        raise invalid_field("kind, weight, cluster")
    if (
        not np.isfinite([value, cost]).all()
        or cost < 0
        or (budget is not None and (not np.isfinite(budget) or budget < 0))
    ):
        raise invalid_field("value, cost, budget")
    return None if budget is None or not cost else int(Fraction(str(budget)) // Fraction(str(cost)))


@method(
    id="uplift.policy",
    kind="model",
    tier="validated",
    needs=CrossSection,
    estimands=("policy value",),
    designs=("random", "self_selected"),
    assumptions=("obs.exchangeability", "obs.positivity", "policy.independent"),
    references=("arXiv:1702.02896", "arXiv:1905.05389"),
    coverage=("test_policy.py::test_policy_value",),
    inference="influence",
)
def policy(
    cs: CrossSection,
    score: UpliftModel | ArrayLike | Predict,
    *,
    value: float = 1.0,
    cost: float = 0.0,
    budget: float | None = None,
    kind: str = "threshold",
    seed: int = 0,
) -> Policy:
    """Evaluate targeting under overlap, unconfoundedness and independent rows.

    For each baseline b in {0,1}, average (assign-b)*(value*AIPW-cost)
    with a normal 95% interval (arXiv:1702.02896, 1905.05389). Intervals
    treat the allocation rule as fixed, ignoring uncertainty in budget cutoffs.
    Supply an independently trained and selected model, matrix callable or
    fixed CATE vector. A vector supports threshold replay only on the original
    ordered batch. Only models carry overlap information. Tree mode distils
    scores on a random half and reports results on the remaining rows.
    Budget is total money per batch. The tree selects eligible leaves.
    Within those leaves require positive predicted net benefit whenever known.
    Rank by that benefit under a cap, breaking ties by input order.
    Vectors replay on the original and evaluation batches in order.
    For new capped batches supply independent predictions via assign(X, score=...).
    Both splits may use the same feature. Boundaries are estimated from
    training rows only. A depth-two tree cannot represent arbitrary effects or guarantee
    near-optimal allocation. Evaluation uses two-fold linear/logistic nuisance fits.

    Examples
    --------
    >>> frame = pd.DataFrame(dict(x=[0,1]*50,d=[0,0,1,1]*25,y=[0,0,0,1]*25))
    >>> policy(CrossSection(frame,"y","d",("x",)),frame.x).share
    0.5
    """
    limit = _capacity(cs, kind, value, cost, budget)
    owner = getattr(score, "__self__", None)
    if isinstance(owner, UpliftModel) and score == owner.predict:
        score = owner
    overlap = isinstance(score, UpliftModel) and score.overlaps(cs)
    if overlap:
        warnings.warn(tr("policy.overlap"), UserWarning, stacklevel=2)
    x = _matrix(cs.data, cs.covariates)
    predict = _predictor(cs, x, score, value, cost)
    net = predict(x)
    tree = None
    ranking: Ranking = None
    rows = np.arange(len(x))
    if kind == "tree":
        tree, ranking, rows = _fit_tree(x, net, score, predict, limit, seed, rows)
        predict = tree.predict
        net = predict(x[rows])
        cs = CrossSection(cs.data.iloc[rows], cs.outcome, cs.treatment, cs.covariates)
    mask = _assign(net, limit, x[rows], ranking)
    contrasts = _contrasts(cs, mask, value, cost, seed)
    rate = float(mask.mean())
    spent = float(mask.sum() * cost)
    names = cs.covariates
    return Policy(
        contrasts, rate, spent, rows, names, predict, limit, tree, overlap, value, cost, ranking
    )


def _fit_tree(
    x: Vector,
    net: Vector,
    score: UpliftModel | ArrayLike | Predict,
    predict: Predict,
    limit: int | None,
    seed: int,
    rows: NDArray[np.intp],
) -> tuple[_Node, Ranking, NDArray[np.intp]]:
    ranking: Ranking = None
    train, rows = np.array_split(np.random.default_rng(seed).permutation(rows), 2)
    if len(rows) < 2:
        raise invalid_field("rows")
    # Preserve ranking at both evaluation and deployment capacities.
    hurdle = np.zeros(1)
    if limit != 0:
        # A future batch can exceed capacity even when development fits.
        ranking = (
            predict
            if isinstance(score, UpliftModel) or callable(score)
            else _Replay(x.copy(), net, rows.copy())
        )
        if limit is not None and limit < len(x):
            q = [max(0.0, 1 - limit / n) for n in (len(rows), len(x))]
            hurdle = _hurdles(net[train], q)
    tree = _tree(x[train], net[train], hurdle)
    return tree, ranking, rows


def _contrasts(
    cs: CrossSection, mask: NDArray[np.bool_], value: float, cost: float, seed: int
) -> dict[str, Interval]:
    pseudo = learner(cs, folds=2, repeats=1, seed=seed).oof_scores
    if not np.isfinite(pseudo).all():
        raise invalid_field("overlap")
    gain = value * pseudo - cost
    return {"none": _interval(mask * gain), "all": _interval((mask.astype(float) - 1) * gain)}
