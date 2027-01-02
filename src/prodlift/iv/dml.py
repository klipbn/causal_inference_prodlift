"""Orthogonal IV moments with independent observations (arXiv:1608.00060)."""

from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy.stats import chi2

from prodlift.core.checks import Check
from prodlift.core.contracts import CrossSection
from prodlift.core.effect import Effect, Interval
from prodlift.core.errors import invalid_field
from prodlift.core.registry import method
from prodlift.stats import crossfit
from prodlift.stats._linear_cov import unidentified
from prodlift.stats.linear import Ridge
from prodlift.stats.logit import Logit

from .anderson_rubin import _region
from .diagnostics import Array, strength_check
from .tsls import _ASSUMPTIONS, _exclusion, tsls

_PLIV = (*_ASSUMPTIONS, "iv.linear")
_IIVM = (*_ASSUMPTIONS, "iv.monotonicity", "iv.overlap")


def _scores(
    x: Array,
    y: Array,
    d: Array,
    z: Array,
    parts: ArrayLike,
    models: tuple[Any, Any, Any],
    clip: float | None,
) -> tuple[Array, bool]:
    outcome, treatment, instrument = models
    m = crossfit.predict(instrument, x, z, parts)
    if clip is None:
        u = y - crossfit.predict(outcome, x, y, parts)
        v = d - crossfit.predict(treatment, x, d, parts)
        return np.column_stack((u, v)) * (z - m)[:, None], False
    if np.any((m < 0) | (m > 1)):
        raise invalid_field("instrument_model")
    p = np.clip(m, clip, 1 - clip)

    def contrast(a: Array, model: Any) -> Array:
        g0 = crossfit.predict(model, x, a, parts, subset=z == 0)
        g1 = crossfit.predict(model, x, a, parts, subset=z == 1)
        return g1 - g0 + z * (a - g1) / p - (1 - z) * (a - g0) / (1 - p)

    return np.column_stack((contrast(y, outcome), contrast(d, treatment))), bool(np.any(p != m))


def _result(
    cs: CrossSection,
    scores: Array,
    binary: bool,
    clipped: bool,
    level: float,
    exclusion: str | None,
    confirmed: bool,
) -> Effect:
    n = len(scores)
    total = scores.sum(axis=0, keepdims=True)
    a, b = total[0]
    if abs(b) <= np.finfo(float).eps * np.abs(scores[:, 1]).sum():
        raise unidentified()
    theta = float(a / b)
    influence = (scores[:, 0] - theta * scores[:, 1]) / b
    # Invert the studentized moment before dividing by the first stage.
    errors = scores - total / n
    ar = _region(total, errors, chi2.ppf(level, 1))
    variance = errors[:, 1] @ errors[:, 1]
    f = float(b * b / variance) if variance else np.inf
    checks = [strength_check(f), _exclusion(exclusion, confirmed), *cs.issues()]
    if clipped:
        checks.append(Check("iv.clipped", "fail", True, params={"summary": True}))
    meta: dict[str, Any] = {"ar": ar.parts, "first_stage_f": f}
    if binary:
        meta["complier_share"] = float(b / n)
        if not 0 < b <= n:
            checks.append(Check("iv.share_invalid", "fail", True, params={"summary": True}))
    if len(ar.parts) != 1:
        checks.append(Check("iv.disconnected", "fail", True, params={"summary": True}))
    low, high = ar.parts[0] if len(ar.parts) == 1 else (np.nan, np.nan)
    return Effect(
        "iv.dml_iivm" if binary else "iv.dml_pliv",
        cs.outcome,
        "LATE" if binary else "IV",
        Interval(theta, low, high),
        level=level,
        se=float(np.linalg.norm(influence)),
        influence=influence,
        n={"rows": n},
        inference="Anderson-Rubin DML",
        checks=tuple(checks),
        meta=meta,
        assumptions=_IIVM if binary else _PLIV,
        tables={"anderson_rubin": pd.DataFrame(ar.parts, columns=["low", "high"])},
    )


def _unadjusted(
    cs: CrossSection,
    d: Array,
    z: Array,
    binary: bool,
    level: float,
    exclusion: str | None,
    confirmed: bool,
) -> Effect:
    e = tsls(cs, level=level, exclusion=exclusion, assume_exclusion=confirmed)
    if not binary:
        return replace(e, assumptions=_PLIV)
    share = float(d[z == 1].mean() - d[z == 0].mean())
    checks = list(e.checks)
    if share <= 0:
        checks.append(Check("iv.share_invalid", "fail", True, params={"summary": True}))
    return replace(
        e,
        estimand="LATE",
        assumptions=_IIVM,
        checks=tuple(checks),
        meta={**e.meta, "complier_share": share},
    )


def _fit(
    cs: CrossSection,
    models: tuple[Any, Any, Any],
    folds: ArrayLike,
    repeats: int,
    seed: int,
    level: float,
    clip: float | None,
    exclusion: str | None,
    confirmed: bool,
) -> Effect:
    if not cs.treatment or len(cs.instruments) != 1 or cs.cluster or cs.weight:
        raise invalid_field("treatment, instruments, cluster, weight")
    if not 0 < level < 1 or not isinstance(repeats, (int, np.integer)) or repeats < 1:
        raise invalid_field("level, repeats")
    names = ("outcome_model", "treatment_model", "instrument_model")
    for name, model in zip(names, models, strict=True):
        if model is not None and not hasattr(model, "fit"):
            raise invalid_field(name)
    binary = clip is not None
    z = cs.data[cs.instruments[0]].to_numpy(float)
    y = cs.data[cs.outcome].to_numpy(float)
    try:
        d = cs.data[cs.treatment].to_numpy(float)
    except (ValueError, TypeError) as exc:
        raise invalid_field("treatment") from exc
    if not np.isfinite(d).all() or not np.ptp(d) or not np.ptp(z):
        raise invalid_field("instruments, treatment")
    if binary and not (np.isin(z, [0, 1]).all() and np.isin(d, [0, 1]).all()):
        raise invalid_field("instruments, treatment")
    if not cs.covariates:
        return _unadjusted(cs, d, z, binary, level, exclusion, confirmed)
    x = cs.data[list(cs.covariates)].to_numpy(float)
    rng = np.random.default_rng(seed)
    outcome, treatment, instrument = models
    learners = (
        Ridge() if outcome is None else outcome,
        Ridge() if treatment is None else treatment,
        (Logit() if binary else Ridge()) if instrument is None else instrument,
    )
    scores = np.zeros((len(y), 2))
    clipped = False
    count = repeats if isinstance(folds, (int, np.integer)) else 1
    for _ in range(count):
        parts = (
            crossfit.folds(len(y), int(folds), strata=z if binary else None, rng=rng)
            if isinstance(folds, (int, np.integer))
            else folds
        )
        pair, bad = _scores(x, y, d, z, parts, learners, clip)
        scores += pair / count
        clipped |= bad
    return _result(cs, scores, binary, clipped, level, exclusion, confirmed)


@method(
    id="iv.dml_pliv",
    needs=CrossSection,
    estimands=("IV",),
    designs=("instrument",),
    assumptions=_PLIV,
    references=("arXiv:1608.00060",),
    inference="Anderson-Rubin DML",
    tier="validated",
    coverage=("test_iv_dml.py::test_iv_dml",),
)
def dml_pliv(
    cs: CrossSection,
    outcome_model: Any = None,
    treatment_model: Any = None,
    instrument_model: Any = None,
    *,
    folds: ArrayLike = 5,
    repeats: int = 1,
    seed: int = 0,
    level: float = 0.95,
    assume_exclusion: bool = False,
    exclusion: str | None = None,
) -> Effect:
    """Solve E[(Z-m(X))(Y-l(X)-theta(D-r(X)))]=0 for a constant slope.

    Requires independent rows and one relevant, conditionally exogenous
    excluded instrument (arXiv:1608.00060).
    Average row moments across repeats. Fixed fold labels imply one split.
    A conditional claim requires explicit confirmation and a rationale.

    Examples
    --------
    >>> z = np.arange(100) % 2
    >>> df = pd.DataFrame(dict(z=z, d=z, y=2*z+np.sin(np.arange(100))))
    >>> round(dml_pliv(CrossSection(df,"y","d", instruments=("z",))).absolute.value)
    2
    """
    return _fit(
        cs,
        (outcome_model, treatment_model, instrument_model),
        folds,
        repeats,
        seed,
        level,
        None,
        exclusion,
        assume_exclusion,
    )


@method(
    id="iv.dml_iivm",
    needs=CrossSection,
    estimands=("LATE",),
    designs=("instrument",),
    assumptions=_IIVM,
    references=("arXiv:1608.00060",),
    inference="Anderson-Rubin DML",
    tier="validated",
    coverage=("test_iv_dml.py::test_iv_dml",),
)
def dml_iivm(
    cs: CrossSection,
    outcome_model: Any = None,
    treatment_model: Any = None,
    instrument_model: Any = None,
    *,
    folds: ArrayLike = 5,
    repeats: int = 1,
    seed: int = 0,
    level: float = 0.95,
    clip: float = 0.01,
    assume_exclusion: bool = False,
    exclusion: str | None = None,
) -> Effect:
    """Divide augmented outcome and uptake contrasts for binary Z and D.

    Requires independent rows and one relevant, conditionally exogenous
    excluded instrument (arXiv:1608.00060). Assume monotonicity and overlap.
    Average row moments across repeats. Fixed fold labels imply one split.
    A conditional claim requires explicit confirmation and a rationale.

    Examples
    --------
    >>> z = np.arange(100) % 2
    >>> df = pd.DataFrame(dict(z=z, d=z, y=2*z+np.sin(np.arange(100))))
    >>> round(dml_iivm(CrossSection(df,"y","d", instruments=("z",))).absolute.value)
    2
    """
    if not 0 < clip < 0.5:
        raise invalid_field("clip")
    return _fit(
        cs,
        (outcome_model, treatment_model, instrument_model),
        folds,
        repeats,
        seed,
        level,
        clip,
        exclusion,
        assume_exclusion,
    )
