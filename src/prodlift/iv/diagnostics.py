"""First-stage projections in orthonormal instrument coordinates."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.stats import chi2

from prodlift.core.checks import Check
from prodlift.core.contracts import CrossSection
from prodlift.core.errors import invalid_field
from prodlift.core.registry import method
from prodlift.stats._linear_cov import unidentified

Array = NDArray[np.float64]


@dataclass
class Stage:
    x: Array
    z: Array
    yd: Array
    partial: Array
    q: Array
    fitted: Array
    residual: Array
    df: int


def _center(a: Array) -> Array:
    # Remove the common offset before summing to retain small differences.
    delta = a - a[:1]
    return np.asarray(delta - delta.mean(axis=0), dtype=np.float64)


def _scaled(a: Array) -> Array:
    scale = np.max(np.abs(a), axis=0)
    if not np.all(np.isfinite(scale)) or np.any(scale == 0):
        raise unidentified()
    return np.asarray(a / scale, dtype=np.float64)


def stage(cs: CrossSection) -> Stage:
    if not cs.instruments or not cs.treatment or cs.weight or cs.cluster:
        raise invalid_field("treatment, instruments, weight, cluster")
    df = cs.data
    cov = df[list(cs.covariates)].to_numpy(dtype=float)
    z = df[list(cs.instruments)].to_numpy(dtype=float)
    try:
        yd = df[[cs.outcome, cs.treatment]].to_numpy(dtype=float)
    except (ValueError, TypeError) as exc:
        raise invalid_field("treatment") from exc
    degrees = len(df) - 1 - cov.shape[1] - z.shape[1]
    if degrees <= 0 or not np.isfinite(yd).all():
        raise unidentified()
    x = np.column_stack((np.ones(len(df)), _scaled(_center(cov))))
    design = np.column_stack((x, _scaled(_center(z))))
    centered = _center(yd)
    # Participation must vary beyond controls, even for a perfect first stage.
    uptake = np.column_stack((x, _scaled(centered[:, 1])))
    for matrix in (design, uptake):
        if np.linalg.matrix_rank(matrix) < matrix.shape[1]:
            raise unidentified()
    basis = np.linalg.qr(design)[0]
    controls, q = basis[:, : x.shape[1]], basis[:, x.shape[1] :]
    partial = centered - controls @ (controls.T @ centered)
    fitted = q.T @ partial
    return Stage(x, z, yd, partial, q, fitted, partial - q @ fitted, degrees)


def strength(s: Stage) -> Check:
    # Montiel Olea–Pflueger: trace of HC1 covariance in whitened coordinates.
    # Cancel the common scale before squaring very small or large values.
    scale = np.max(np.abs(s.partial[:, 1]))
    if not scale:
        raise unidentified()
    v = s.residual[:, 1] / scale
    fitted = s.fitted[:, 1] / scale
    trace = float(np.sum((s.q * v[:, None]) ** 2) * len(v) / s.df)
    signal = float(fitted @ fitted)
    if not np.isfinite([signal, trace]).all() or (not trace and not signal):
        raise unidentified()
    f = signal / trace if trace else np.inf
    return strength_check(f)


def strength_check(f: float) -> Check:
    thresholds = {"5%": 37.418, "10%": 23.109, "20%": 15.062, "30%": 12.039}
    limit = thresholds["10%"]
    weak = f < limit
    return Check(
        "iv.weak" if weak else "iv.strong",
        "fail" if weak else "pass",
        True,
        f,
        limit,
        {"summary": True, "thresholds": thresholds},
    )


@method(
    id="iv.effective_f",
    needs=CrossSection,
    kind="diagnostic",
    tier="certified",
    golden=("rd_iv.card.first_stage_F_HC1",),
    coverage=("test_iv.py::test_diagnostics",),
    references=("doi:10.1080/00401706.2013.806694",),
)
def effective_f(cs: CrossSection, *, level: float = 0.95, seed: int = 0) -> Check:
    """Test first-stage strength under independent heteroskedastic sampling.

    Use the conservative 5% critical value for 10% worst-case relative bias.
    The published cutoffs are fixed irrespective of the AR confidence level.
    Example: effective_f(cs).statistic
    """
    if not 0 < level < 1:
        raise invalid_field("level")
    return strength(stage(cs))


def sargan(s: Stage, residual: Array) -> Check:
    """Homoskedastic overidentification test, n R² of IV residuals on instruments."""
    scores = s.q.T @ residual
    total = residual @ residual
    stat = float(len(residual) * (scores @ scores) / total) if total else 0.0
    p = float(chi2.sf(stat, s.q.shape[1] - 1))
    return Check(
        "iv.sargan", "fail" if p < 0.05 else "pass", True, stat, params={"p": p, "summary": True}
    )
