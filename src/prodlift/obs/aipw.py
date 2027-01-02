"""Repeated cross-fitting for augmented and targeted contrasts."""

from copy import deepcopy
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from ..core.contracts import CrossSection
from ..core.effect import Effect
from ..core.errors import invalid_field
from ..core.registry import method
from ..stats import crossfit
from ..stats.linear import Ridge
from ..stats.logit import Logit
from ._overlap import Overlap, Vector, diagnose, make_effect

_ASSUMPTIONS = ("obs.exchangeability", "obs.positivity")
_TARGETS = ("ATE", "ATT", "ATO")


class _Result(NamedTuple):
    estimate: float
    variance: float
    influence: Vector
    overlap: Overlap


def _predict(
    model: Any, x: Vector, y: Vector, parts: ArrayLike | None, w: Vector | None, use: Any
) -> Vector:
    if parts is not None:
        return crossfit.predict(model, x, y, parts, weights=w, subset=use)
    try:
        fitted = deepcopy(model)
    except (TypeError, RuntimeError):
        fitted = model
    kwargs = {} if w is None else {"sample_weight": w[use]}
    fitted.fit(x[use], y[use], **kwargs)
    return crossfit._forecast(fitted, x)


def _split(
    cs: CrossSection,
    parts: ArrayLike | None,
    params: dict[str, Any],
    outcome: Any,
    propensity: Any,
    target: Any,
    predictions: list[tuple[Vector, Vector, Vector]] | None = None,
) -> _Result:
    df = cs.data
    x = df[list(cs.covariates)].to_numpy(float) if cs.covariates else np.ones((len(df), 1))
    y = df[cs.outcome].to_numpy(float)
    d = df[cs.treatment].to_numpy(float)
    w = None if cs.weight is None else df[cs.weight].to_numpy(float)
    p = _predict(propensity, x, d, parts, w, d >= 0)
    trim = params["trim"]
    if np.any((p < 0) | (p > 1)) or (trim == 0 and np.any((p == 0) | (p == 1))):
        raise invalid_field("propensity, trim")
    p_safe = np.where((p < trim) | (p > 1 - trim), 0.5, p)
    estimand = params["estimand"]
    # h + (D-p)h' accounts for dependence of the target population on p.
    h = q = np.ones(len(y))
    if estimand == "ATT":
        h, q = p_safe, d
    if estimand == "ATO":
        h, q = p_safe * (1 - p_safe), (d - p_safe) ** 2
    h1, h0 = h / p_safe, h / (1 - p_safe)
    overlap = diagnose(cs, weights=np.where(d, h1, h0), propensity=p, trim=trim)
    base = overlap.keep.astype(float)
    if w is not None:
        base *= w
    m0 = _predict(outcome, x, y, parts, w, d == 0)
    m1 = y if estimand == "ATT" else _predict(outcome, x, y, parts, w, d == 1)
    if predictions is not None:
        predictions.append((p, m0, m1))
    if target is not None:
        m1, m0 = target(y, d, m1, m0, h1, h0, base, params["bounds"], estimand == "ATT")
    correction = d * h1 * (y - m1) - (1 - d) * h0 * (y - m0)
    contrast = m1 - m0
    mass = base @ q
    estimate = float(base @ (q * contrast + (correction if target is None else 0)) / mass)
    influence = base * (q * (contrast - estimate) + correction) / mass
    groups = (
        influence
        if cs.cluster is None
        else pd.Series(influence).groupby(df[cs.cluster].to_numpy()).sum().to_numpy()
    )
    if len(groups) < 2:
        raise invalid_field("cluster")
    return _Result(
        estimate, float(groups @ groups * len(groups) / (len(groups) - 1)), influence, overlap
    )


def _estimate(
    cs: CrossSection,
    outcome_model: Any,
    propensity_model: Any,
    folds: ArrayLike,
    repeats: int,
    trim: float,
    estimand: str,
    seed: int,
    level: float,
    target: Any = None,
    bounds: tuple[float, float] | None = None,
    predictions: list[tuple[Vector, Vector, Vector]] | None = None,
) -> Effect:
    if not cs.treatment or set(cs.data[cs.treatment]) != {0, 1}:
        raise invalid_field("treatment")
    _validate_options(estimand, repeats, trim, outcome_model, propensity_model)
    params = {
        "estimand": estimand,
        "repeats": repeats,
        "trim": trim,
        "level": level,
        "folds": np.asarray(folds).tolist(),
    }
    if bounds is not None:
        params["bounds"] = bounds
    rng = np.random.default_rng(seed)
    cluster = None if cs.cluster is None else cs.data[cs.cluster].to_numpy()
    results = []
    for _ in range(repeats):
        parts: ArrayLike | None = folds
        if isinstance(folds, (int, np.integer)):
            parts = (
                None
                if folds == 1
                else crossfit.folds(
                    len(cs.data), int(folds), cluster=cluster, strata=cs.data[cs.treatment], rng=rng
                )
            )
        elif cluster is not None and pd.Series(folds).groupby(cluster).nunique().max() > 1:
            raise invalid_field("folds, cluster")
        results.append(
            _split(
                cs,
                parts,
                params,
                Ridge() if outcome_model is None else outcome_model,
                Logit() if propensity_model is None else propensity_model,
                target,
                predictions,
            )
        )
        if parts is None or not isinstance(folds, (int, np.integer)):
            break
    return _combine(cs, results, params, seed, target is not None, outcome_model, propensity_model)


def _combine(
    cs: CrossSection,
    results: list[_Result],
    params: dict[str, Any],
    seed: int,
    tmle: bool,
    outcome: Any,
    propensity: Any,
) -> Effect:
    values = np.array([r.estimate for r in results])
    center = float(np.median(values))
    variances = np.array([r.variance for r in results])
    se = float(np.sqrt(np.median(variances + (values - center) ** 2)))
    selected = int(np.argmin(abs(values - center)))
    r = results[selected]
    for key, model in (("outcome_model", outcome), ("propensity_model", propensity)):
        if model is not None:
            params[key] = type(model).__name__
    return make_effect(
        cs,
        r.overlap,
        method="obs.tmle" if tmle else "obs.aipw",
        estimand=params["estimand"],
        estimate=center,
        se=se,
        level=params["level"],
        inference="influence",
        influence=r.influence[:, None],
        assumptions=_ASSUMPTIONS,
        tables={
            "splits": pd.DataFrame(
                {
                    "estimate": values,
                    "se": np.sqrt(variances),
                    "trimmed_fraction": [s.overlap.trimmed_fraction for s in results],
                }
            )
        },
        meta={"params": params, "seed": seed, "diagnostic_split": selected},
    )


@method(
    id="obs.aipw",
    tier="certified",
    needs=CrossSection,
    estimands=_TARGETS,
    designs=("self_selected",),
    assumptions=_ASSUMPTIONS,
    references=("arXiv:1608.00060",),
    golden=("observational.nhefs.aipw_ate",),
    coverage=("test_aipw.py::test_robustness", "test_obs.py::test_few_clusters"),
    inference="influence",
)
def aipw(
    cs: CrossSection,
    *,
    outcome_model: Any = None,
    propensity_model: Any = None,
    folds: ArrayLike = 5,
    repeats: int = 5,
    trim: float = 0.01,
    estimand: str = "ATE",
    seed: int = 0,
    level: float = 0.95,
) -> Effect:
    """Estimate an augmented inverse probability weighted contrast.

    Under exchangeability and overlap, average the fitted contrast plus
    signed inverse-weighted residuals (arXiv:1608.00060). ATE and ATT
    allow one misspecified nuisance, ATO requires the true propensity.
    Fixed partitions run once. Diagnostics describe the split nearest
    the median. Pass custom models again when replaying the result.

    Examples
    --------
    >>> df = pd.DataFrame(dict(y=[1,2,3,4]*10,d=[0,0,1,1]*10,x=[0,1]*20))
    >>> aipw(CrossSection(df,"y","d",("x",)), folds=1).estimand
    'ATE'
    """
    return _estimate(
        cs, outcome_model, propensity_model, folds, repeats, trim, estimand, seed, level
    )


def _validate_options(
    estimand: str, repeats: int, trim: float, outcome_model: Any, propensity_model: Any
) -> None:
    if (
        estimand not in _TARGETS
        or not isinstance(repeats, int)
        or repeats < 1
        or not 0 <= trim < 0.5
    ):
        raise invalid_field("estimand, repeats, trim")
    for name, model in (("outcome_model", outcome_model), ("propensity_model", propensity_model)):
        if model is not None and not hasattr(model, "fit"):
            raise invalid_field(name)
