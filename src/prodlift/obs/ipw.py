import re
import warnings

import numpy as np
import pandas as pd

from ..core.contracts import CrossSection
from ..core.effect import Effect
from ..core.errors import NotIdentified, diagnostic, invalid_field
from ..core.registry import method
from ..stats import logit
from ._overlap import Vector, diagnose, make_effect


def _inputs(cs: CrossSection, estimand: str) -> tuple[Vector, Vector, Vector, Vector]:
    if estimand not in ("ATE", "ATT", "ATO"):
        raise invalid_field("estimand")
    if not cs.treatment or not cs.data[cs.treatment].isin([0, 1]).all():
        raise invalid_field("treatment")
    d = cs.data[cs.treatment].to_numpy(float)
    if d.min() == d.max():
        raise NotIdentified(diagnostic("obs.empty", group=str(int(1 - d[0]))))
    w = np.ones_like(d) if cs.weight is None else cs.data[cs.weight].to_numpy(float)
    x = cs.data[list(cs.covariates)].to_numpy(float)
    x = x - x.mean(axis=0)
    sd = x.std(axis=0)
    x = x / np.where(sd > 0, sd, 1)
    return np.column_stack([np.ones_like(d), x]), d, cs.data[cs.outcome].to_numpy(float), w


def _propensity(x: Vector, d: Vector, w: Vector) -> Vector:
    # The ridge fallback for separation would invalidate the likelihood scores.
    with warnings.catch_warnings():
        # Some NumPy builds for macOS warn about correct matrix products.
        message = re.escape(diagnostic("logit.separation"))
        warnings.filterwarnings("error", message, RuntimeWarning)
        try:
            p = logit.fit(d, x, weights=w).predict(x)
        except RuntimeWarning as exc:
            raise NotIdentified(diagnostic("obs.no_propensity")) from exc
    if np.any((p == 0) | (p == 1)):
        raise NotIdentified(diagnostic("obs.no_propensity"))
    return p


def _correction(x: Vector, d: Vector, w: Vector, p: Vector, gradient: Vector) -> Vector:
    """Project the logit-scale derivative through the inverse information."""
    info = x.T @ ((w * p * (1 - p))[:, None] * x)
    direction = np.linalg.lstsq(info, x.T @ gradient, rcond=None)[0]
    return w * (d - p) * (x @ direction)


def _se(cs: CrossSection, phi: Vector) -> float:
    if cs.cluster is not None:
        phi = np.asarray(
            np.bincount(pd.factorize(cs.data[cs.cluster])[0], weights=phi), dtype=np.float64
        )
        if len(phi) < 2:
            raise invalid_field("cluster")
    return float(np.linalg.norm(phi))


@method(
    tier="certified",
    id="obs.ipw",
    needs=CrossSection,
    estimands=("ATE", "ATT", "ATO"),
    designs=("self_selected",),
    assumptions=("obs.exchangeability", "obs.logistic"),
    references=("arXiv:1404.1785",),
    golden=("observational.nhefs.ipw_hajek_ate", "observational.nhefs.overlap_weights_ato"),
    coverage=("test_obs.py::test_obs_null",),
    inference="sandwich",
)
def ipw(
    cs: CrossSection,
    estimand: str = "ATE",
    *,
    level: float = 0.95,
    post_treatment: tuple[str, ...] = (),
) -> Effect:
    """Contrast Hájek means assuming overlap, exchangeability and linear log odds.

    Divide the target tilt (1, p or p(1-p)) by the observed arm probability
    and normalize within arms (Li et al., arXiv:1404.1785). Include the
    fitted propensity score in the sandwich variance.

    Examples
    --------
    >>> cs=CrossSection(pd.DataFrame(dict(y=[1,2,3,4],a=[0,0,1,1])),"y","a")
    >>> round(ipw(cs).absolute.value)
    2
    """
    x, d, y, w = _inputs(cs, estimand)
    p = _propensity(x, d, w)
    if estimand == "ATE":
        weights = np.where(d == 1, 1 / p, 1 / (1 - p))
        derivative = p - d
    elif estimand == "ATT":
        weights = np.where(d == 1, 1, p / (1 - p))
        derivative = 1 - d
    else:
        weights = np.where(d == 1, 1 - p, p)
        derivative = 1 - d - p
    overlap = diagnose(cs, weights=weights, propensity=p, post_treatment=post_treatment)
    phi = np.zeros_like(y)
    value = 0.0
    for arm, sign in ((1, 1), (0, -1)):
        rows = d == arm
        v = overlap.weights[rows]
        share = v / v.sum()
        mean = share @ y[rows]
        value += sign * mean
        phi[rows] = sign * share * (y[rows] - mean)
    phi += _correction(x, d, w, p, phi * derivative)
    return make_effect(
        cs,
        overlap,
        method="obs.ipw",
        estimand=estimand,
        estimate=float(value),
        se=_se(cs, phi),
        influence=phi,
        inference="sandwich",
        level=level,
        assumptions=("obs.exchangeability", "obs.logistic"),
    )
