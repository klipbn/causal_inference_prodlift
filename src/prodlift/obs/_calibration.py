"""Newton calibration and linearization of the fitted balance equations."""

import numpy as np
from scipy.special import expit

from ..core.contracts import CrossSection
from ..core.effect import Effect
from ..core.errors import NotIdentified, diagnostic, invalid_field
from ._overlap import Vector, diagnose, make_effect

ASSUMPTIONS = (
    "conditional exchangeability",
    "overlap",
    "correct tilt model",
    "independent sampling units",
)


def _terms(eta: Vector, d: Vector, mode: str) -> tuple[Vector, Vector, Vector, Vector]:
    """Return dual loss, negative gradient, curvature and outcome weights."""
    if mode == "ATO":
        p = expit(eta)
        return np.logaddexp(0, eta) - d * eta, d - p, p * (1 - p), expit((1 - 2 * d) * eta)
    with np.errstate(over="ignore"):
        if mode == "ATE":
            sign = 2 * d - 1
            h = np.exp(-sign * eta)
            return h - sign * eta, sign * (1 + h), h, 1 + h
        target = d if mode == "ATT" else np.ones_like(d)
        h = np.where(d == 0, np.exp(eta), 0.0)
        return h - target * eta, target - h, h, h + (d if mode == "ATT" else 0)


def _fit(
    x: Vector, d: Vector, b: Vector, mode: str, error: NotIdentified
) -> tuple[Vector, Vector, Vector]:
    beta = np.zeros(x.shape[1])
    for _ in range(100):
        loss, r, h, w = _terms(x @ beta, d, mode)
        g = x.T @ (b * r)
        H = x.T @ ((b * h)[:, None] * x)
        step = np.linalg.lstsq(H, g, rcond=None)[0]
        if np.max(np.abs(g)) < 1e-11 * b.sum() and np.linalg.norm(step) < 1e-7:
            return w, b * r, b * h
        if not g @ step > 0:
            break
        scale = 1.0
        for _ in range(50):
            trial = beta + scale * step
            change = b @ (_terms(x @ trial, d, mode)[0] - loss)
            if change <= -1e-4 * scale * (g @ step) + 1e-14 * b.sum():
                beta = trial
                break
            scale *= 0.5
        else:
            break
    raise error


def _adjust(x: Vector, r: Vector, h: Vector, slope: Vector) -> Vector:
    """Implicit derivative through the estimated tilt."""
    coef = np.linalg.lstsq(x.T @ (h[:, None] * x), x.T @ slope, rcond=None)[0]
    return r * (x @ coef)


def _observed_mean(
    cs: CrossSection, method: str, estimand: str, y: Vector, d: Vector, fitted: float
) -> float:
    # Preserve the source reduction for the observed ATT mean only.
    # Linearization uses the unrounded estimating equations.
    if (
        method == "obs.entropy_balance"
        and estimand == "ATT"
        and cs.weight is None
        and cs._outcome_float32
    ):
        with np.errstate(over="ignore", invalid="ignore"):
            observed = y[d == 1].mean(dtype=np.float32)
        if np.isfinite(observed):
            return float(observed)
    return fitted


def calibrate(
    cs: CrossSection, method: str, estimand: str, level: float, post: tuple[str, ...]
) -> Effect:
    if estimand not in ("ATT", "ATE", "ATO"):
        raise invalid_field("estimand")
    if not cs.treatment or not cs.data[cs.treatment].isin([0, 1]).all():
        raise invalid_field("treatment")
    d = cs.data[cs.treatment].to_numpy(float)
    y = cs.data[cs.outcome].to_numpy(float)
    b = np.ones_like(d) if cs.weight is None else cs.data[cs.weight].to_numpy(float)
    z = cs.data[list(cs.covariates)].to_numpy(float)
    z = z - z.mean(0)
    x = np.column_stack((np.ones_like(d), z / np.where(z.std(0) > 0, z.std(0), 1)))
    error = NotIdentified(
        diagnostic("obs.infeasible", features=", ".join(cs.covariates) or cs.treatment)
    )
    if np.unique(d).size < 2:
        raise error
    separate = estimand == "ATE" and method == "obs.entropy_balance"
    if separate:
        w0, r0, h0 = _fit(x, d, b, "population", error)
        w1, r1, h1 = _fit(x, 1 - d, b, "population", error)
        w = w0 + w1
    else:
        w, r, h = _fit(x, d, b, estimand, error)
    a = diagnose(cs, weights=w, post_treatment=post)
    if len(a.balance) and a.balance.after.abs().max() > 1e-6:
        raise error
    control = a.weights * (1 - d)
    treated = a.weights * d
    m0 = control @ y / control.sum()
    m1 = treated @ y / treated.sum()
    u0 = (y - m0) / control.sum()
    u1 = (y - m1) / treated.sum()
    influence = treated * u1 - control * u0
    if separate:
        influence += _adjust(x, r1, h1, h1 * u1) - _adjust(x, r0, h0, h0 * u0)
    else:
        influence -= _adjust(x, r, h, h * (d * u1 + (1 - d) * u0))
    m1 = _observed_mean(cs, method, estimand, y, d, float(m1))
    units = influence
    if cs.cluster:
        units = np.bincount(
            np.unique(cs.data[cs.cluster], return_inverse=True)[1], weights=influence
        )
        if len(units) < 2:
            raise error
    return make_effect(
        cs,
        a,
        method=method,
        estimand=estimand,
        estimate=float(m1 - m0),
        se=float(np.linalg.norm(units)),
        level=level,
        influence=influence[:, None],
        assumptions=ASSUMPTIONS,
    )
