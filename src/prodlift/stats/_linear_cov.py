"""Sandwich corrections and rank of absorbed dummy matrices."""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from prodlift.core.errors import NotIdentified, diagnostic, invalid_field

Array = NDArray[np.float64]
Codes = NDArray[np.intp]


def unidentified() -> NotIdentified:
    return NotIdentified(diagnostic("linear.rank"))


def encode(labels: ArrayLike, n: int) -> Codes:
    # Python integers spanning int64 and uint64 would otherwise promote to float64.
    a = labels if isinstance(labels, np.ndarray) else np.asarray(labels, dtype=object)
    if a.shape != (n,):
        raise invalid_field("groups")
    c = np.asarray(pd.factorize(a)[0], dtype=np.intp)
    if np.min(c) < 0:
        raise invalid_field("groups")
    return c


def clusters(cluster: ArrayLike | None, kind: str, n: int) -> tuple[Codes, ...]:
    if kind == "twoway":
        # A shared float dtype would merge distinct integer IDs above 2**53.
        if isinstance(cluster, (tuple, list)) and len(cluster) == 2 and n != 2:
            return encode(cluster[0], n), encode(cluster[1], n)
        a = np.asarray(cluster, dtype=object)
        if a.shape == (n, 2):
            a = a.T
        if a.shape != (2, n):
            raise invalid_field("cluster")
        return encode(a[0], n), encode(a[1], n)
    if kind == "cluster":
        if cluster is None:
            raise invalid_field("groups")
        return (encode(cluster, n),)
    return ()


def nested(g: Codes, c: Codes) -> bool:
    last = np.empty(int(np.max(g)) + 1, dtype=np.intp)
    last[g] = c
    return bool(np.array_equal(last[g], c))


def dummies(groups: Sequence[Codes]) -> Array:
    return np.column_stack([np.eye(int(np.max(g)) + 1)[g] for g in groups])


def rank(groups: Sequence[Codes]) -> int:
    """Count independent indicators, including one intercept per connected component."""
    sizes = [int(np.max(g)) + 1 for g in groups]
    if len(groups) < 2:
        return sum(sizes)
    if len(groups) == 2:
        a, b = groups
        n = sum(sizes)
        graph = coo_matrix((np.ones(len(a)), (a, b + sizes[0])), shape=(n, n))
        return int(n - connected_components(graph, directed=False, return_labels=False))
    return int(np.linalg.matrix_rank(dummies(groups)))


def leverage(groups: Sequence[Codes], w: Array) -> Array:
    if not groups:
        return np.zeros_like(w)
    if len(groups) == 1:
        g = groups[0]
        return np.asarray(w / np.bincount(g, w)[g], dtype=float)
    a = dummies(groups) * np.sqrt(w[:, None])
    return np.asarray(np.einsum("ij,ji->i", a, np.linalg.pinv(a)), float)


def cr1(scores: Array, g: Codes, k: int) -> Array:
    n = len(scores)
    count = int(np.max(g)) + 1
    if count < 2:
        raise invalid_field("cluster")
    sums = np.column_stack([np.bincount(g, x) for x in scores.T])
    return np.asarray(sums.T @ sums * (count / (count - 1)) * ((n - 1) / (n - k)), float)


def sandwich(kind: str, s: Array, k: int, h: Array, groups: tuple[Codes, ...]) -> Array:
    """HC corrections, Cameron-Gelbach-Miller inclusion-exclusion or Bartlett HAC."""
    n = len(s)
    if groups:
        result = cr1(s, groups[0], k)
        if len(groups) == 2:
            a, b = groups
            both = encode(a.astype(np.int64) * (int(np.max(b)) + 1) + b, n)
            result += cr1(s, b, k) - cr1(s, both, k)
        return result
    if kind in ("HC2", "HC3"):
        if np.max(h) >= 1 - 1e-12:
            raise unidentified()
        s = s / (1 - h[:, None]) ** (0.5 if kind == "HC2" else 1.0)
    cov = s.T @ s
    if kind in ("HC0", "HC2", "HC3"):
        return cov
    if kind.startswith("HAC:") and kind[4:].isdecimal():
        lags = int(kind[4:])
        for lag in range(1, min(n, lags + 1)):
            cross = s[lag:].T @ s[:-lag]
            cov += (1 - lag / (lags + 1)) * (cross + cross.T)
    elif kind != "HC1":
        raise invalid_field("vcov")
    return cov * n / (n - k)
