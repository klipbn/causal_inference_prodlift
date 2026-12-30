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


def stage(cs: CrossSection) -> Stage:
    if not cs.instruments or not cs.treatment or cs.weight or cs.cluster:
        raise invalid_field("treatment, instruments, weight, cluster")
    df = cs.data
    x = np.column_stack((np.ones(len(df)), df[list(cs.covariates)]))
    z = df[list(cs.instruments)].to_numpy(dtype=float)
    try:
        yd = df[[cs.outcome, cs.treatment]].to_numpy(dtype=float)
    except (ValueError, TypeError) as exc:
        raise invalid_field("treatment") from exc
    design = np.column_stack((x, z))
    degrees = len(df) - design.shape[1]
    if degrees <= 0 or not np.isfinite(yd).all() or np.linalg.matrix_rank(design) < design.shape[1]:
        raise unidentified()
    basis = np.linalg.qr(design)[0]
    controls, q = basis[:, : x.shape[1]], basis[:, x.shape[1] :]
    partial = yd - controls @ (controls.T @ yd)
    # QR leaves roundoff even when controls explain all participation.
    tol = np.finfo(float).eps * max(design.shape)
    if np.linalg.norm(partial[:, 1]) <= tol * np.linalg.norm(yd[:, 1]):
        raise unidentified()
    fitted = q.T @ partial
    return Stage(x, z, yd, partial, q, fitted, partial - q @ fitted, degrees)


def strength(s: Stage) -> Check:
    # Montiel Olea–Pflueger: trace of HC1 covariance in whitened coordinates.
    v = s.residual[:, 1]
    trace = float(np.sum((s.q * v[:, None]) ** 2) * len(v) / s.df)
    signal = float(s.fitted[:, 1] @ s.fitted[:, 1])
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
