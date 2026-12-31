"""EconML adapter with shared cross-fitted marginal inference."""

from dataclasses import replace
from importlib import import_module
from typing import Any

import numpy as np

from ..core.contracts import CrossSection
from ..core.errors import MissingExtra, invalid_field
from ..core.i18n import tr
from ..core.registry import lookup
from ..uplift.learner import _shared
from ..uplift.model import UpliftModel, Vector


def _validate_forest(cs: CrossSection, folds: int, params: dict[str, Any]) -> None:
    if not cs.covariates or {cs.treatment, cs.outcome}.intersection(cs.covariates):
        raise invalid_field("covariates")
    if not isinstance(folds, (int, np.integer)) or folds < 2:
        raise invalid_field("folds")
    if "random_state" in params or not params.get("honest", True):
        raise invalid_field("seed, honest")


def forest(
    cs: CrossSection,
    *,
    outcome_model: Any = None,
    propensity: Any = None,
    folds: int = 5,
    repeats: int = 5,
    trim: float = 0.01,
    seed: int = 0,
    level: float = 0.95,
    **params: Any,
) -> UpliftModel:
    """Fit an honest generalized random forest under exchangeability and overlap.

    Estimate the local slope of Y-E[Y|X] on D-P(D=1|X) using out-of-fold
    nuisance predictions (arXiv:1610.01271, 1712.04912). Marginal inference
    uses AIPW. Pass CausalForest options such as n_estimators by keyword.
    Use independent rows for selection and a third sample for evaluation.

    Examples
    --------
    >>> import pandas as pd
    >>> df = pd.DataFrame(dict(x=range(200),d=[0,1]*100,y=[1,2]*100))
    >>> forest(CrossSection(df,"y","d",("x",))).predict(df).shape
    (200,)
    """
    try:
        forest_class = import_module("econml.grf").CausalForest
    except ImportError as exc:
        raise MissingExtra(tr("forest.missing")) from exc
    _validate_forest(cs, folds, params)
    ate, (p, m0, m1), scores, oof = _shared(
        cs, outcome_model, propensity, folds, repeats, trim, seed, level
    )
    keep = np.isfinite(oof)
    data = cs.data.loc[keep]
    x = data[list(cs.covariates)].to_numpy(float)
    d = data[cs.treatment].to_numpy(float) - p[keep]
    y = data[cs.outcome].to_numpy(float) - ((1 - p) * m0 + p * m1)[keep]
    weights = None if cs.weight is None else data[cs.weight].to_numpy(float)
    settings = {
        "inference": False,
        "n_estimators": 64,
        "min_samples_leaf": 20,
        "n_jobs": 4,
        **params,
    }
    model = forest_class(random_state=seed, **settings)
    model.fit(x, d, y, sample_weight=weights)

    def predict(z: Vector) -> Vector:
        return np.asarray(model.predict(z), dtype=float).reshape(-1)

    effect = replace(ate, meta={**ate.meta, "kind": "forest"})
    return UpliftModel.from_fit(
        cs, scores, effect, lookup("uplift.learner"), predict, oof_scores=oof
    )


__all__ = ["forest"]
