"""Cross-fitted orthogonal scores and repeated sample splitting (arXiv:1608.00060)."""

from dataclasses import replace
from importlib import import_module
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from ..core.checks import Check
from ..core.contracts import CrossSection
from ..core.effect import Effect
from ..core.errors import invalid_field
from ..core.registry import method
from ..stats import crossfit
from ..stats.linear import Ridge
from ..stats.logit import Logit
from ._overlap import Vector, diagnose, make_effect


def _score(
    x: Vector,
    y: Vector,
    d: Vector,
    parts: ArrayLike,
    outcome: Any,
    treatment: Any,
    irm: bool,
    clip: float,
) -> tuple[dict[str, float], Vector, Vector]:
    m = crossfit.predict(treatment, x, d, parts)
    if irm:
        if np.any((m < 0) | (m > 1)):
            raise invalid_field("propensity_model")
        p = np.clip(m, clip, 1 - clip)
        g0 = crossfit.predict(outcome, x, y, parts, subset=d == 0)
        g1 = crossfit.predict(outcome, x, y, parts, subset=d == 1)
        fitted = np.where(d == 1, g1, g0)
        signal = g1 - g0 + d * (y - g1) / p - (1 - d) * (y - g0) / (1 - p)
        theta = float(signal.mean())
        score = signal - theta
        residual = y - fitted
        alpha = d / p - (1 - d) / (1 - p)
        riesz = 2 / (p * (1 - p)) - alpha**2
    else:
        fitted = crossfit.predict(outcome, x, y, parts)
        v = d - m
        moment = v @ v
        if moment <= np.finfo(float).eps * np.sum((d - d.mean()) ** 2):
            raise invalid_field("treatment")
        theta = float(v @ (y - fitted) / moment)
        score = v * (y - fitted - theta * v) / (moment / len(v))
        residual = y - fitted - theta * v
        riesz = 2 / np.mean(v**2) - (v / np.mean(v**2)) ** 2
    # Orthogonal moments for the product of residual and Riesz variances.
    sigma = np.mean(residual**2)
    nu = np.mean(riesz)
    product_score = nu * (residual**2 - sigma) + sigma * (riesz - nu)
    influence = score / len(y)
    se = np.sqrt(np.sum(influence * influence))
    row = {
        "estimate": float(theta),
        "sensitivity_product": float(sigma * nu),
        "product_variance": float(np.sum(product_score * product_score) / len(y) ** 2),
        "product_covariance": float(np.sum(influence * product_score) / len(y)),
        "se": float(se),
        "outcome_rmse": float(np.sqrt(np.mean((y - fitted) ** 2))),
        "treatment_rmse": float(np.sqrt(np.mean((d - m) ** 2))),
        "max_variance_share": float((np.max(np.abs(influence)) / se) ** 2) if se else 0.0,
    }
    return row, influence, m


def _arrays(cs: CrossSection, irm: bool) -> tuple[Vector, Vector, Vector, bool]:
    if cs.weight or cs.cluster or not cs.treatment or not cs.covariates:
        raise invalid_field("weight, cluster, treatment, covariates")
    x = cs.data[list(cs.covariates)].to_numpy(float)
    y = cs.data[cs.outcome].to_numpy(float)
    try:
        d = cs.data[cs.treatment].to_numpy(float)
    except (TypeError, ValueError) as exc:
        raise invalid_field("treatment") from exc
    binary = np.isin(d, [0, 1]).all()
    if (irm and not binary) or not np.isfinite(d).all() or np.ptp(d) == 0:
        raise invalid_field("treatment")
    return x, y, d, bool(binary)


def _fit(
    cs: CrossSection,
    outcome: Any,
    treatment: Any,
    folds: ArrayLike,
    repeats: int,
    seed: int,
    level: float,
    irm: bool,
    clip: float,
) -> Effect:
    if not isinstance(repeats, (int, np.integer)) or repeats < 1 or not 0 < clip < 0.5:
        raise invalid_field("repeats, clip")
    names = ("outcome_model", "propensity_model" if irm else "treatment_model")
    for name, model in zip(names, (outcome, treatment), strict=True):
        if model is not None and not hasattr(model, "fit"):
            raise invalid_field(name)
    x, y, d, binary = _arrays(cs, irm)
    if outcome is None:
        outcome = Ridge()
    if treatment is None:
        treatment = Logit() if irm else Ridge()
    rng = np.random.default_rng(seed)
    if isinstance(folds, (int, np.integer)):
        splits = [
            crossfit.folds(len(y), int(folds), strata=d if irm else None, rng=rng)
            for _ in range(repeats)
        ]
    else:
        splits = [np.asarray(folds)]
    rows, inf, ms = zip(
        *(_score(x, y, d, f, outcome, treatment, irm, clip) for f in splits), strict=True
    )
    table = pd.DataFrame(rows)
    theta = float(table.estimate.median())
    se = float(np.sqrt(np.median(table.se**2 + (table.estimate - theta) ** 2)))
    span = float(np.ptp(table.estimate))
    share = float(table.max_variance_share.max())
    checks = (
        Check("dml.split", "warn" if span > se else "pass", statistic=span, threshold=se),
        Check("dml.influence", "warn" if share > 0.5 else "pass", statistic=share, threshold=0.5),
    )
    overlap = None
    if irm:
        m = np.mean(ms, axis=0)
        p = np.clip(m, clip, 1 - clip)
        overlap = diagnose(cs, weights=d / p + (1 - d) / (1 - p), propensity=m)
    elif binary:
        overlap = diagnose(cs)
    return make_effect(
        cs,
        overlap,
        method="obs.dml_irm" if irm else "obs.dml_plr",
        estimand="ATE" if irm else "slope",
        estimate=theta,
        se=se,
        level=level,
        checks=checks,
        tables={"splits": table},
        influence=inf[0] if len(rows) == 1 else None,
        assumptions=("dml.irm" if irm else "dml.plr",),
    )


@method(
    id="obs.dml_plr",
    needs=CrossSection,
    estimands=("slope",),
    designs=("self_selected",),
    assumptions=("dml.plr",),
    references=("arXiv:1608.00060",),
    inference="normal",
    tier="certified",
    golden=("dml.plr",),
    coverage=("test_dml.py::test_dml_coverage",),
)
def dml_plr(
    cs: CrossSection,
    outcome_model: Any = None,
    treatment_model: Any = None,
    *,
    folds: ArrayLike = 5,
    repeats: int = 5,
    seed: int = 0,
    level: float = 0.95,
) -> Effect:
    """Regress residual Y on residual D under a constant partially linear effect.

    Requires independent observations, conditional exogeneity and residual
    treatment variation (arXiv:1608.00060). Fixed fold labels imply one split.

    Examples
    --------
    >>> x = np.arange(30)
    >>> df = pd.DataFrame(dict(x=x,d=x%2,y=x+2*(x%2)))
    >>> round(dml_plr(CrossSection(df,"y","d",("x",))).absolute.value)
    2
    """
    effect = _fit(cs, outcome_model, treatment_model, folds, repeats, seed, level, False, 0.01)
    # The registry retains only class names. Record whether a default refit is safe.
    models = (outcome_model, treatment_model)
    if all(type(model).__module__.startswith("sklearn.") for model in models):
        linear = import_module("sklearn.linear_model").LinearRegression

        defaults = linear().get_params()
        if all(type(model) is linear and model.get_params() == defaults for model in models):
            return replace(effect, meta={**effect.meta, "default_linear_regression": True})
    return effect


@method(
    id="obs.dml_irm",
    needs=CrossSection,
    estimands=("ATE",),
    designs=("self_selected",),
    assumptions=("dml.irm",),
    references=("arXiv:1608.00060",),
    inference="normal",
    tier="certified",
    golden=("dml.irm_ate",),
    coverage=("test_dml.py::test_dml_coverage",),
)
def dml_irm(
    cs: CrossSection,
    outcome_model: Any = None,
    propensity_model: Any = None,
    *,
    folds: ArrayLike = 5,
    repeats: int = 5,
    seed: int = 0,
    level: float = 0.95,
    clip: float = 0.01,
) -> Effect:
    """Average augmented inverse probability scores for binary treatment.

    Requires independent rows, unconfoundedness and overlap (arXiv:1608.00060).
    Clip probabilities without deleting rows. Fixed fold labels imply one split.

    Examples
    --------
    >>> x = np.arange(100)
    >>> df = pd.DataFrame(dict(x=x,d=x%2,y=x+2*(x%2)))
    >>> round(dml_irm(CrossSection(df,"y","d",("x",))).absolute.value)
    2
    """
    return _fit(cs, outcome_model, propensity_model, folds, repeats, seed, level, True, clip)
