"""Cross-fitting for nuisance functions (arXiv:1608.00060)."""

from copy import Error, deepcopy
from pickle import PicklingError
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from prodlift.core.errors import invalid_data


def _codes(values: ArrayLike, n: int, field: str) -> NDArray[np.intp]:
    a = np.asarray(values)
    if a.shape != (n,) or pd.isna(a).any():
        raise invalid_data(field)
    return np.asarray(pd.factorize(a)[0], dtype=np.intp)


def folds(
    n: int,
    k: int,
    *,
    cluster: ArrayLike | None = None,
    strata: ArrayLike | None = None,
    rng: np.random.Generator,
) -> NDArray[np.intp]:
    """Randomly assign independent units to k nonempty folds.

    Balance rows within strata, keeping clusters intact. With unequal or
    mixed clusters, balance is approximate.

    Examples
    --------
    >>> f = folds(6, 3, rng=np.random.default_rng(0))
    >>> np.bincount(f).tolist()
    [2, 2, 2]
    """
    if not 2 <= k <= n:
        raise invalid_data("n, k")
    s = np.zeros(n, dtype=np.intp) if strata is None else _codes(strata, n, "strata")
    if cluster is None:
        # Carry the remainder across strata to avoid starving later folds.
        order = rng.permutation(n)
        order = order[np.argsort(s[order], kind="stable")]
        result = np.empty(n, dtype=np.intp)
        result[order] = rng.permutation(k)[np.arange(n) % k]
        return result

    groups = _codes(cluster, n, "cluster")
    sizes = np.bincount(groups)
    if sizes.size < k:
        raise invalid_data("cluster, k")
    order = rng.permutation(sizes.size)
    order = order[np.argsort(-sizes[order], kind="stable")]
    rows = np.argsort(groups, kind="stable")
    ends = sizes.cumsum()
    loads = np.zeros(k, dtype=np.intp)
    counts = np.zeros((int(np.max(s)) + 1, k), dtype=np.intp)
    assignment = np.empty(sizes.size, dtype=np.intp)
    for i, g in enumerate(order):
        labels, freq = np.unique(s[rows[ends[g] - sizes[g] : ends[g]]], return_counts=True)
        # Minimize the increase in squared stratum counts, breaking ties by load.
        cost = freq @ counts[labels]
        candidates = np.flatnonzero(loads == 0 if i < k else cost == np.min(cost))
        j = rng.choice(candidates[loads[candidates] == np.min(loads[candidates])])
        counts[labels, j] += freq
        loads[j] += sizes[g]
        assignment[g] = j
    return assignment[groups]


def _forecast(estimator: Any, X: NDArray[Any] | pd.DataFrame) -> NDArray[np.float64]:
    if hasattr(estimator, "predict_proba"):
        p = np.asarray(estimator.predict_proba(X), dtype=float)
        if p.ndim == 2:
            if p.shape[1] != 2:
                raise invalid_data("predict_proba")
            p = p[:, 1]
    else:
        p = np.asarray(estimator.predict(X), dtype=float)
    if p.shape == (len(X), 1):
        p = p[:, 0]
    if p.shape != (len(X),) or not np.isfinite(p).all():
        raise invalid_data("predict")
    return p


def predict(
    model: Any,
    X: ArrayLike,
    y: ArrayLike,
    folds: ArrayLike,
    *,
    weights: ArrayLike | None = None,
    subset: ArrayLike | None = None,
) -> NDArray[np.float64]:
    """Predict every held-out row using only training rows from other folds.

    Supply an unfitted estimator and independent fold assignments. A boolean
    subset restricts training only. Binary predict_proba takes precedence
    over hard labels and returns the second class probability.

    Each fold gets a deep copy when possible. If copying is unsupported,
    the original estimator is refitted in place and fit must reset all
    learned state on every call.

    Examples
    --------
    >>> class Average:
    ...     def fit(self, X, y):
    ...         self.value = y.mean()
    ...     def predict(self, X):
    ...         return np.full(len(X), self.value)
    >>> predict(Average(), [[1], [2]], [4, 5], [0, 1]).tolist()
    [5.0, 4.0]
    """
    x = X if isinstance(X, pd.DataFrame) else np.asarray(X)
    target = np.asarray(y)
    if x.ndim != 2 or target.shape != (len(x),) or len(x) < 2:
        raise invalid_data("X, y")
    n = len(x)
    parts = _codes(folds, n, "folds")
    use = np.ones(n, dtype=bool) if subset is None else np.asarray(subset)
    if use.shape != (n,) or use.dtype != bool:
        raise invalid_data("subset")
    w = None if weights is None else np.asarray(weights, dtype=float)
    if w is not None and (w.shape != (n,) or not np.isfinite(w).all() or (w < 0).any()):
        raise invalid_data("weights")
    out = np.empty(n)
    for part in range(int(np.max(parts)) + 1):
        test = parts == part
        train = use & ~test
        if not train.any() or (w is not None and not w[train].any()):
            raise invalid_data("folds, subset, weights")
        try:
            estimator = deepcopy(model)
        except (Error, TypeError, PicklingError, RuntimeError):
            estimator = model
        kwargs = {} if w is None else {"sample_weight": w[train]}
        estimator.fit(x[train], target[train], **kwargs)
        out[test] = _forecast(estimator, x[test])
    return out
