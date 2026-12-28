"""Group-time contrasts with unit influence functions."""

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from ..core._panel import PanelArrays
from ..core.contracts import Panel
from ..core.errors import NotIdentified
from ..core.i18n import tr
from ..stats import logit

Float = NDArray[np.float64]
Mask = NDArray[np.bool_]


def contrast(y: Float, w: Float, z: Mask, x: Float, method: str) -> tuple[float, Float]:
    """Difference of normalized means with nuisance score corrections."""
    if not x.shape[1]:
        a = w * z
        b = w * ~z
        a /= a.sum()
        b /= b.sum()
        u, v = (a * y).sum(), (b * y).sum()
        return float(u - v), a * (y - u) - b * (y - v)
    x = np.column_stack((np.ones(len(y)), x))
    a = w * z
    a /= a.sum()
    c = w * ~z
    p = None
    b = c.copy()
    if method != "reg":
        p = logit.fit(z, x, weights=w).predict(x)
        if np.any((p <= 0) | (p >= 1)):
            raise NotIdentified(tr("did.support"))
        b *= p / (1 - p)
    # DR augmentation shares the treated denominator. IPW uses Hajek weights.
    b /= w[z].sum() if method == "dr" else b.sum()
    residual = y
    if method != "ipw":
        root = np.sqrt(c)
        design = x * root[:, None]
        inverse = np.linalg.pinv(design)
        residual = y - x @ (inverse @ (root * y))
    u, v = a @ residual, b @ residual
    center = 0.0 if method == "dr" else v
    f = a * (residual - (u - v + center)) - b * (residual - center)
    if method != "ipw":
        # Derivative of the residual contrast with respect to control OLS.
        f -= ((a - b) @ x @ inverse) * root * residual
    if p is not None:
        info = x.T @ ((w * p * (1 - p))[:, None] * x)
        gradient = x.T @ (b * (residual - center))
        f -= w * (z - p) * (x @ (np.linalg.pinv(info) @ gradient))
    return float(u - v), f


def pair(
    a: PanelArrays, j: int, k: int, use: Mask, treated: Mask, method: str
) -> tuple[float, Float]:
    """Use baseline covariates and each period's own exposure weights."""
    z = treated[use]
    x = a.covariates[use, k]
    w = a.weights[use, j]
    y = a.Y[use, j]
    if np.array_equal(w, a.weights[use, k]):
        return contrast(y - a.Y[use, k], w, z, x, method)
    post, f = contrast(y, w, z, x, method)
    pre, h = contrast(a.Y[use, k], a.weights[use, k], z, x, method)
    return post - pre, f - h


_COLUMNS = [
    "group",
    "t",
    "base",
    "event",
    "launch",
    "att",
    "treated",
    "controls",
    "weight",
    "j",
    "k",
    "start",
]


def cells(
    panel: Panel, a: PanelArrays, control: str, method: str, base: str, anticipation: int
) -> tuple[pd.DataFrame, Float]:
    """Return original time labels and an N by cell influence matrix."""
    if a.cohort is None:
        raise NotIdentified(tr("did.reversal"))
    times = panel.data[panel.time].drop_duplicates().sort_values().array
    n, m = a.Y.shape
    never = a.cohort == np.inf
    onset = np.searchsorted(a.periods.astype(object), a.cohort.astype(object))
    rows = []
    columns = []
    for start in np.unique(onset[~never]):
        treated = onset == start
        ref = start - anticipation - 1
        if ref < 0 or start >= m:
            continue
        for j in range(int(base == "varying"), m):
            k = j - 1 if base == "varying" and j <= ref else ref
            free = (
                never
                if control == "never"
                else never | ((onset > max(j, k) + anticipation) & ~treated)
            )
            use = (treated | free) & np.isfinite(a.Y[:, j]) & np.isfinite(a.Y[:, k])
            members = treated & use
            if not members.any() or not (free & use).any():
                continue
            value, f = pair(a, j, k, use, treated, method)
            phi = np.zeros(n)
            phi[use] = f * n
            columns.append(phi)
            launch = bool(a.launch[members, j].any())
            rows.append(
                (
                    times[start],
                    times[j],
                    times[k],
                    j - start,
                    launch,
                    value,
                    members.sum(),
                    (free & use).sum(),
                    a.weights[members, j].sum(),
                    j,
                    k,
                    start,
                )
            )
    if not rows:
        raise NotIdentified(tr("did.support"))
    table = pd.DataFrame(rows, columns=_COLUMNS)
    return table, np.stack(columns, axis=1)


def standard_error(f: Float, clusters: NDArray[np.intp]) -> Float:
    """Sum influences inside clusters before squaring."""
    count = int(np.max(clusters)) + 1
    if count < len(f):
        sums = np.zeros((count, *f.shape[1:]))
        np.add.at(sums, clusters, f)
    else:
        sums = f
    return np.asarray(np.sqrt(np.einsum("i...,i...->...", sums, sums)) / len(f), dtype=float)
