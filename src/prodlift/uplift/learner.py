"""Meta-learners using the same held-out nuisance fits as marginal AIPW."""

from collections.abc import Callable
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from pickle import PicklingError, dumps
from typing import Any
from weakref import ReferenceType, ref

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from ..core.contracts import CrossSection
from ..core.effect import Effect
from ..core.errors import invalid_field
from ..core.registry import lookup, method
from ..obs.aipw import _estimate
from ..stats.crossfit import _forecast
from ..stats.linear import Ridge
from ..stats.logit import Logit
from .model import UpliftModel, Vector

Predict = Callable[[Vector], Vector]


def _fit(model: Any, x: Vector, y: Vector, w: Vector | None) -> Predict:
    fitted = deepcopy(model)
    kwargs = {} if w is None else {"sample_weight": w.copy()}
    fitted.fit(x.copy(), y.copy(), **kwargs)
    return lambda z: _forecast(fitted, z)


def _cate(
    cs: CrossSection,
    kind: str,
    outcome: Any,
    propensity: Any,
    effect: Any,
    nuisance: tuple[Vector, Vector, Vector],
    scores: Vector,
) -> Predict:
    x = cs.data[list(cs.covariates)].to_numpy(float)
    d = cs.data[cs.treatment].to_numpy(float)
    y = cs.data[cs.outcome].to_numpy(float)
    w = None if cs.weight is None else cs.data[cs.weight].to_numpy(float)
    p, m0, m1 = nuisance
    keep = np.isfinite(scores)
    if kind == "s":
        predict = _fit(outcome, np.column_stack((x, d)), y, w)
        return lambda z: predict(np.c_[z, np.ones(len(z))]) - predict(np.c_[z, np.zeros(len(z))])
    if kind == "dr":
        return _fit(effect, x[keep], scores[keep], None if w is None else w[keep])
    if kind == "r":
        residual = (d - p)[keep]
        marginal = (1 - p) * m0 + p * m1
        weights = residual**2
        if w is not None:
            weights *= w[keep]
        return _fit(effect, x[keep], (y - marginal)[keep] / residual, weights)

    def arm(group: int, target: Vector) -> Predict:
        use = d == group
        return _fit(
            outcome if kind == "t" else effect, x[use], target[use], None if w is None else w[use]
        )

    if kind == "t":
        control, treated = arm(0, y), arm(1, y)
        return lambda z: treated(z) - control(z)
    tau0, tau1 = arm(0, m1 - y), arm(1, y - m0)
    prob = _fit(propensity, x, d, w)

    def blend(z: Vector) -> Vector:
        e = prob(z)
        if np.any((e < 0) | (e > 1)):
            raise invalid_field("propensity")
        return e * tau0(z) + (1 - e) * tau1(z)

    return blend


Nuisance = tuple[Vector, Vector, Vector]
_cache: (
    tuple[ReferenceType[CrossSection], tuple[Any, ...], Effect, Nuisance, Vector, Vector] | None
) = None


def _clear(owner: ReferenceType[CrossSection]) -> None:
    global _cache
    if _cache is not None and _cache[0] is owner:
        _cache = None


def _scores(cs: CrossSection, nuisance: Nuisance, trim: float) -> Vector:
    p, m0, m1 = nuisance
    d = cs.data[cs.treatment].to_numpy(float)
    y = cs.data[cs.outcome].to_numpy(float)
    use = (p >= trim) & (p <= 1 - trim)
    scores = np.full(len(y), np.nan)
    scores[use] = (m1 - m0)[use] + np.where(
        d[use], (y - m1)[use] / p[use], -(y - m0)[use] / (1 - p[use])
    )
    return scores


def _median_scores(
    cs: CrossSection, ate: Effect, raw: list[Vector]
) -> tuple[Vector, dict[str, list[int]]]:
    """Normalize each central split by its own retained mass before averaging."""
    central = [int(ate.meta["diagnostic_split"])]
    if len(raw) % 2 == 0:
        order = np.argsort(ate.tables["splits"]["estimate"].to_numpy(), kind="stable")
        mid = len(order) // 2
        central = order[mid - 1 : mid + 1].tolist()
    n = len(cs.data)
    weights = np.ones(n) if cs.weight is None else cs.data[cs.weight].to_numpy(float)
    scores = np.zeros(n)
    trimmed = {}
    for i in central:
        keep = ~np.isnan(raw[i])
        trimmed[str(i)] = np.flatnonzero(~keep).tolist()
        retained = weights[keep]
        scores[keep] += raw[i][keep] * (n * retained / retained.sum())
    return scores / len(central), trimmed


def _shared(
    cs: CrossSection,
    outcome_model: Any,
    propensity: Any,
    folds: ArrayLike,
    repeats: int,
    trim: float,
    seed: int,
    level: float,
) -> tuple[Effect, Nuisance, Vector, Vector]:
    """Reuse deterministic nuisance predictions while the same contract lives."""
    global _cache
    if propensity is not None and not hasattr(propensity, "fit"):
        raise invalid_field("propensity")
    # Snapshot mutable inputs, including row order (ignored by contract fingerprints).
    # Store only digests. No model deserialization is needed, even for local classes.
    try:
        states = (object.__getstate__(outcome_model), object.__getstate__(propensity))
        settings = sha256(dumps((states, np.asarray(folds), repeats, trim, seed, level))).digest()
    except (PicklingError, TypeError, AttributeError, RecursionError):
        # Copyable estimators can contain non-serializable parameters.
        settings = None
    if settings is not None:
        digest = sha256(pd.util.hash_pandas_object(cs.data).to_numpy().tobytes()).digest()
        key = (digest, tuple(cs.data.columns), type(outcome_model), type(propensity), settings)
        entry = _cache
        if entry is not None and entry[0]() is cs and entry[1] == key:
            return deepcopy(entry[2]), entry[3], entry[4], entry[5]
    predictions: list[tuple[Vector, Vector, Vector]] = []
    ate = _estimate(
        cs,
        outcome_model,
        propensity,
        folds,
        repeats,
        trim,
        "ATE",
        seed,
        level,
        predictions=predictions,
    )
    # Split ranks depend on every outcome, including the held-out row.
    p, m0, m1 = np.mean(predictions, axis=0)
    nuisance = (p, m0, m1)
    raw = [_scores(cs, fit, trim) for fit in predictions]
    oof_scores = np.mean(raw, axis=0)
    scores, trimmed = _median_scores(cs, ate, raw)
    ate = replace(ate, meta={**ate.meta, "score_trimmed": trimmed})
    if settings is not None:
        _cache = (ref(cs, _clear), key, deepcopy(ate), nuisance, scores, oof_scores)
    return ate, nuisance, scores, oof_scores


@method(
    id="uplift.learner",
    tier="validated",
    needs=CrossSection,
    estimands=("ATE", "CATE"),
    designs=("random", "self_selected"),
    assumptions=("obs.exchangeability", "obs.positivity"),
    references=("arXiv:1706.03461", "arXiv:1712.04912", "arXiv:2004.14497"),
    coverage=("test_uplift.py::test_accuracy", "test_uplift.py::test_interval"),
    inference="influence",
)
def learner(
    cs: CrossSection,
    *,
    kind: str = "dr",
    outcome_model: Any = None,
    propensity: Any = None,
    effect_model: Any = None,
    folds: ArrayLike = 5,
    repeats: int = 5,
    trim: float = 0.01,
    seed: int = 0,
    level: float = 0.95,
) -> UpliftModel:
    """Estimate conditional effects under exchangeability and overlap.

    S contrasts a pooled regression, T separate arms and X blends imputed
    effects (arXiv:1706.03461). R regresses residual ratios with squared
    treatment residual weights (1712.04912). DR regresses augmented inverse
    probability scores (2004.14497). All return the same AIPW marginal
    estimate for identical nuisances. The descriptive scores use the median split by ATE.
    Each central split contributes zero for trimmed rows and scales retained
    pseudo-outcomes by n times their weight divided by total retained weight.
    Average both contributions for even repeat counts. Never use these
    outcome-selected scores for training, ranking or policy evaluation.
    R and X use row-wise means of held-out nuisance predictions. DR uses
    oof_scores, the mean of held-out pseudo-outcomes across all repeats.
    Trimming in any repeat excludes the row from DR and R.
    Supply copyable estimators, including sample_weight support for R.
    Re-supply custom models when replaying the effect.

    Examples
    --------
    >>> df = pd.DataFrame(dict(x=[0,1]*20,d=[0,0,1,1]*10,y=[1,2,3,4]*10))
    >>> learner(CrossSection(df,"y","d",("x",))).predict(df).shape
    (40,)
    """
    _validate_learner(cs, kind, folds, effect_model)
    ate, nuisance, scores, oof_scores = _shared(
        cs, outcome_model, propensity, folds, repeats, trim, seed, level
    )
    predict = _cate(
        cs,
        kind,
        Ridge() if outcome_model is None else outcome_model,
        Logit() if propensity is None else propensity,
        Ridge() if effect_model is None else effect_model,
        nuisance,
        oof_scores,
    )
    return UpliftModel.from_fit(
        cs,
        scores,
        replace(ate, meta={**ate.meta, "kind": kind}),
        lookup("uplift.learner"),
        predict,
        oof_scores=oof_scores,
    )


def _validate_learner(cs: CrossSection, kind: str, folds: ArrayLike, effect_model: Any) -> None:
    if kind not in ("s", "t", "x", "r", "dr") or not cs.covariates:
        raise invalid_field("kind, covariates")
    if {cs.treatment, cs.outcome}.intersection(cs.covariates):
        raise invalid_field("covariates")
    if np.unique(folds).size < 2 and (not isinstance(folds, (int, np.integer)) or folds < 2):
        raise invalid_field("folds")
    if effect_model is not None and not hasattr(effect_model, "fit"):
        raise invalid_field("effect_model")
