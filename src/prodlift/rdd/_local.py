"""One-sided local polynomial projections and joint score contributions."""

from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from ..core.errors import NotIdentified
from ..core.i18n import tr

Array = NDArray[np.float64]


class Side(NamedTuple):
    estimates: Array
    scores: Array
    effective: int


def neighbors(x: Array, y: Array) -> Array:
    """Estimate noise on sorted scores using three peers and all boundary ties."""
    k = min(3, len(x) - 1)
    i = np.arange(len(x))
    # Only k positions on either side can determine the radius.
    padded = np.pad(x, k, constant_values=(-np.inf, np.inf))
    window = np.lib.stride_tricks.sliding_window_view(padded, 2 * k + 1)
    distances = abs(window - x[:, None])
    radius = np.partition(distances, k, axis=1)[:, k]
    inside = distances <= radius[:, None]
    first = i - k + inside.argmax(axis=1)
    last = i + k - inside[:, ::-1].argmax(axis=1)
    lo = x.searchsorted(x[first])
    hi = x.searchsorted(x[last], side="right")
    count = hi - lo - 1
    sums = np.concatenate(([0.0], np.cumsum(y)))
    return np.asarray(
        np.sqrt(count / (count + 1)) * (y - (sums[hi] - sums[lo] - y) / count), dtype=float
    )


def kernel_weights(u: Array, kernel: str) -> Array:
    """Return unnormalized kernel weights."""
    if kernel == "uniform":
        return (abs(u) <= 1).astype(float)
    return np.maximum(0.0, 1 - (abs(u) if kernel == "triangular" else u**2))


def projection(u: Array, w: Array, p: int, y: Array) -> tuple[Array, Array]:
    """Map outcomes to coefficients without squaring the condition number."""
    design = np.vander(u, p + 1, increasing=True)
    root = np.sqrt(w)
    weighted = root[:, None] * design
    if np.linalg.matrix_rank(weighted) < p + 1:
        raise NotIdentified(tr("rdd.support"))
    operator = np.linalg.pinv(weighted) * root
    return operator, y - design @ (operator @ y)


def left_out(u: Array, w: Array, p: int, residual: Array, groups: NDArray[np.intp]) -> Array:
    """Return residuals from fits that omit the whole cluster of each row (CR3).

    A cluster next to the cutoff pulls the fit towards itself, so its own
    residuals hide its noise. Downdating the normal equations avoids a refit
    for every cluster.
    """
    design = np.vander(u, p + 1, increasing=True)
    weighted = w[:, None] * design
    size = len(np.unique(groups))
    own = np.zeros((size, p + 1, p + 1))
    np.add.at(own, groups, weighted[:, :, None] * design[:, None, :])
    pull = np.zeros((size, p + 1))
    np.add.at(pull, groups, weighted * residual[:, None])
    rest = own.sum(axis=0) - own
    if np.any(np.linalg.matrix_rank(rest, hermitian=True) < p + 1):
        raise NotIdentified(tr("rdd.one_cluster"))
    shift = np.linalg.solve(rest, pull[:, :, None])[:, :, 0]
    return np.asarray(residual + np.sum(design * shift[groups], axis=1), dtype=np.float64)


def side(
    x: Array,
    y: Array,
    h: float,
    b: float,
    p: int,
    kernel: str,
    inference: str,
    weights: Array,
    derivative: int = 0,
    groups: NDArray[np.intp] | None = None,
) -> Side:
    """Fit one sorted side on the union of both bandwidths."""
    if len(x) <= p + 2:
        raise NotIdentified(tr("rdd.support"))
    wh = weights * kernel_weights(x / h, kernel)
    wb = weights * kernel_weights(x / b, kernel)
    main, residual = projection(x / h, wh, p, y)
    pilot, pilot_residual = projection(x / b, wb, p + 1, y)
    target = main[derivative] / h**derivative
    bias = (target @ (x / b) ** (p + 1)) * pilot[-1]
    joint = np.column_stack((target, target - bias))
    if inference == "nn":
        noise = neighbors(x, y - y.mean())[:, None]
    elif groups is not None:
        noise = np.column_stack(
            (
                left_out(x / h, wh, p, residual, groups),
                left_out(x / b, wb, p + 1, pilot_residual, groups),
            )
        )
    else:
        noise = np.column_stack((residual, pilot_residual))
    return Side(y @ joint, joint * noise, int(np.count_nonzero(wh)))
