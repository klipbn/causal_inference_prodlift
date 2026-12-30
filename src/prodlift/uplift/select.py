"""Held-out model comparison by doubly robust squared error."""

import warnings
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import numpy as np

from ..core.contracts import CrossSection
from ..core.errors import DataProblem, invalid_field
from ..core.i18n import tr
from .learner import _shared, learner
from .model import UpliftModel, Vector, _rows


def _loss(scores: Vector, pred: Vector, base: Vector, weights: Vector) -> tuple[float, float]:
    loss = (scores - pred) ** 2
    diff = loss - (scores - base) ** 2
    influence = weights * (diff - np.average(diff, weights=weights)) / weights.mean()
    return float(np.average(loss, weights=weights)), float(
        influence.std(ddof=1) / np.sqrt(len(diff))
    )


def _prepare(
    cs: CrossSection, candidates: Sequence[str | UpliftModel], options: dict[str, Any]
) -> tuple[CrossSection, list[UpliftModel]]:
    if not candidates or isinstance(candidates, str) or cs.cluster:
        raise invalid_field("candidates, cluster")
    if all(isinstance(m, str) for m in candidates):
        order = np.random.default_rng(options["seed"]).permutation(len(cs.data))
        a, b = np.array_split(order, 2)
        train = replace(cs, data=cs.data.iloc[a].reset_index(drop=True))
        cs = replace(cs, data=cs.data.iloc[b].reset_index(drop=True))
        models = [learner(train, kind=k, **options) for k in candidates if isinstance(k, str)]
        # Disjoint positions prove separation even when distinct rows have equal values.
        return cs, models

    models = [m for m in candidates if isinstance(m, UpliftModel)]
    if len(models) != len(candidates):
        raise invalid_field("candidates")
    for model in models:
        if model.overlaps(cs):
            message = tr("uplift.select_overlap")
            warnings.warn(message, UserWarning, stacklevel=3)
            raise DataProblem(message)
    return cs, models


def select(
    cs: CrossSection,
    candidates: Sequence[str | UpliftModel],
    *,
    outcome_model: Any = None,
    propensity: Any = None,
    folds: int = 5,
    repeats: int = 1,
    trim: float = 0.01,
    seed: int = 0,
) -> UpliftModel:
    """Select by held-out DR loss under exchangeability, overlap and independent rows.

    Pass fitted models and fresh validation data, or learner names to split
    cs equally before fitting. Reserve separate data for policy evaluation.
    Fit all preprocessing on training data only. For fitted candidates,
    exact row matches are rejected. Internal splits use row positions.
    Use at least two folds to exclude each outcome from its own nuisance fit.
    Compare mean squared errors against cross-fitted AIPW pseudo-outcomes
    (arXiv:2211.01939). Prefer the first model's training OOF mean unless
    the lowest loss improves on it by two paired standard errors.
    The marginal effect and scores still describe the winning training set.
    Read effect.meta["selection"] for losses in input order and the winner.

    Examples
    --------
    >>> import pandas as pd
    >>> x = np.arange(200.)
    >>> df = pd.DataFrame(dict(x=x,d=x%2,y=x+2*(x%2)))
    >>> select(CrossSection(df,"y","d",("x",)), ["t","dr"]).predict(df).shape
    (200,)
    """
    if not isinstance(folds, (int, np.integer)) or folds < 2:
        raise DataProblem(tr("uplift.select_folds"))
    options: dict[str, Any] = {
        "outcome_model": outcome_model,
        "propensity": propensity,
        "folds": folds,
        "repeats": repeats,
        "trim": trim,
        "seed": seed,
    }
    valid, models = _prepare(cs, candidates, options)
    scores = _shared(valid, **options, level=0.95)[-1]
    return _choose(valid, models, scores)


def _choose(valid: CrossSection, models: list[UpliftModel], scores: Vector) -> UpliftModel:
    keep = np.isfinite(scores)
    if keep.sum() < 2:
        raise invalid_field("trim")
    frame = valid.data.loc[keep]
    w = np.ones(len(frame)) if valid.weight is None else frame[valid.weight].to_numpy(float)
    first = models[0]
    raw = first.oof_scores
    if not np.isfinite(raw).any():
        raise invalid_field("oof_scores")
    value = float(np.mean(raw[np.isfinite(raw)]))
    base = np.full(len(frame), value)
    null = _loss(scores[keep], base, base, w)[0]
    results = [_loss(scores[keep], m.predict(frame), base, w) for m in models]
    i = min(range(len(models)), key=lambda j: results[j][0])
    loss, se = results[i]
    constant = null - loss <= 2 * se
    winner = replace(first, _predict=lambda x: np.full(len(x), value)) if constant else models[i]
    info = {
        "winner": "constant" if constant else winner.effect.meta.get("kind", "custom"),
        "index": None if constant else i,
        "losses": [r[0] for r in results],
        "constant_loss": null,
        "n": len(frame),
    }
    effect = replace(winner.effect, meta={**winner.effect.meta, "selection": info})
    used = np.unique(np.concatenate([_rows(valid), *(m._training for m in models)]))
    return replace(winner, effect=effect, _training=used)
