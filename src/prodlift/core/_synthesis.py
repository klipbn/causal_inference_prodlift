"""Shared DerSimonian-Laird moments and conservative claim propagation."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from .effect import Claim, Effect
from .errors import DataProblem
from .i18n import tr

Float = NDArray[np.float64]
ASSUMPTIONS = ("independent_effects", "comparable_effects")


def _moments(effects: Sequence[Effect]) -> tuple[Float, Float, float, float]:
    x = np.array([e.absolute.value for e in effects], dtype=float)
    s = np.array([e.se for e in effects], dtype=float)
    if len(x) < 2 or not np.isfinite(x).all() or not np.isfinite(s).all() or np.any(s <= 0):
        raise DataProblem(tr("meta.inputs"))
    v = s * s
    w = 1 / v
    df = len(x) - 1
    q = float(w @ (x - (w @ x) / w.sum()) ** 2)
    c = float(w.sum() - w @ w / w.sum())
    if not c > 0:
        raise DataProblem(tr("meta.inputs"))
    return x, v, max(0.0, (q - df) / c), max(0.0, 1 - df / q) if q else 0.0


def _claim(effects: Sequence[Effect]) -> Claim:
    claims = {e.claim for e in effects}
    if claims == {Claim.CAUSAL}:
        return Claim.CAUSAL
    if claims <= {Claim.CAUSAL, Claim.CAUSAL_IF}:
        return Claim.CAUSAL_IF
    return Claim.ASSOCIATION
