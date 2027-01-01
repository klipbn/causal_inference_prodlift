"""Unit-major inputs and refittable synthetic controls."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from ..core._panel import PanelArrays
from ..core.contracts import Panel
from ..core.errors import DataProblem, NotIdentified, invalid_field
from ..core.i18n import tr
from ..stats.simplex import solve

Float = NDArray[np.float64]
Mask = NDArray[np.bool_]


@dataclass(frozen=True)
class Fit:
    arrays: PanelArrays
    target: int
    donors: NDArray[np.intp]
    pre: Mask
    post: Mask
    features: Float | None
    weights: Float
    counterfactual: Float

    @property
    def gap(self) -> Float:
        return np.asarray(self.arrays.Y[self.target] - self.counterfactual, dtype=float)

    def mean(self, values: Float, mask: Mask) -> float:
        return float(np.average(values[mask], weights=self.arrays.weights[self.target, mask]))

    def rmspe(self, mask: Mask) -> float:
        return float(np.sqrt(self.mean(self.gap**2, mask)))

    def exact(self, mask: Mask) -> bool:
        """Recognize a gap within rounding of the donor spread, as the hull test does."""
        y = self.arrays.Y[:, mask]
        spread = float(np.abs(y[self.donors] - y[self.target]).max())
        return self.rmspe(mask) <= 1e-8 * spread

    def ratio(self) -> float:
        """Divide post by pre RMSPE. Exact histories tie at infinity.

        Otherwise rounding noise in the denominator would order them.
        """
        if self.exact(self.pre):
            return 0.0 if self.exact(self.post) else np.inf
        return self.rmspe(self.post) / self.rmspe(self.pre)

    def placebo(self, index: int) -> "Fit":
        """Refit a donor without ever using treated outcomes as controls."""
        target = int(self.donors[index])
        return fit(
            self.arrays, target, np.delete(self.donors, index), self.pre, self.post, self.features
        )


def fit(
    a: PanelArrays,
    target: int,
    donors: NDArray[np.intp],
    pre: Mask,
    post: Mask,
    features: Float | None,
) -> Fit:
    if features is None:
        w = solve(a.Y[donors][:, pre].T, a.Y[target, pre], weights=a.weights[target, pre]).weights
    else:
        w = solve(features[donors].T, features[target]).weights
    # Simplex weights preserve the common level in each period exactly.
    y = a.Y[donors]
    return Fit(a, target, donors, pre, post, features, w, y[0] + w @ (y - y[0]))


def _predictors(x: Any, v: ArrayLike | None, units: NDArray[Any]) -> tuple[Float, Float]:
    try:
        if isinstance(x, pd.DataFrame):
            x = x.loc[units]
        raw = np.asarray(x, dtype=float)
        metric = np.asarray(v, dtype=float)
    except (KeyError, TypeError, ValueError) as error:
        raise invalid_field("predictors / v") from error
    if raw.ndim != 2 or len(raw) != len(units) or not raw.size or not np.isfinite(raw).all():
        raise invalid_field("predictors")
    if metric.ndim == 1:
        metric = np.diag(metric)
    k = raw.shape[1]
    if metric.shape != (k, k) or not np.isfinite(metric).all() or not np.allclose(metric, metric.T):
        raise invalid_field("v")
    d, q = np.linalg.eigh(metric)
    if d[-1] <= 0 or d[0] < -1e-12 * d[-1]:
        raise invalid_field("v")
    return raw, (raw @ q) * np.sqrt(d.clip(min=0))


def prepare(
    panel: Panel,
    match: str = "outcomes",
    predictors: ArrayLike | pd.DataFrame | None = None,
    v: ArrayLike | None = None,
) -> tuple[Fit, bool]:
    a = panel.arrays()
    if not np.isfinite(a.Y).all() or not np.isfinite(a.D).all():
        raise DataProblem(tr("sc.balance"))
    targets = np.flatnonzero(a.D.any(axis=1))
    if len(targets) != 1 or len(a.Y) < 2 or (np.diff(a.D, axis=1) < 0).any():
        raise NotIdentified(tr("sc.design"))
    i = int(targets[0])
    donors = np.flatnonzero(~a.D.any(axis=1))
    pre = a.D[i] == 0
    post = ~pre & ~a.launch[i]
    if not pre.any() or not post.any():
        raise NotIdentified(tr("sc.design"))
    if match == "outcomes" and predictors is None and v is None:
        raw = a.Y[:, pre]
        features = None
    elif match == "predictors":
        raw, features = _predictors(predictors, v, a.units)
    else:
        raise invalid_field("match / predictors / v")
    result = fit(a, i, donors, pre, post, features)
    # Membership is a joint feasibility question, even for singular V.
    delta = raw[donors] - raw[i]
    scale = np.abs(delta).max(axis=0)
    normalized = delta / np.where(scale > 0, scale, 1)
    hull = solve(normalized.T, np.zeros(raw.shape[1])).loss <= 1e-16
    return result, hull
