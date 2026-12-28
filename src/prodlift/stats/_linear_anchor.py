"""Remove additive offsets before the weighted within projection."""

from math import ulp

import numpy as np
from scipy.linalg import qr
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components

from prodlift.stats._linear_cov import Array, Codes, dummies, rank


def anchor(values: Array, fe: tuple[Codes, ...]) -> Array:
    """Remove group offsets before summing weighted values to avoid cancellation."""
    if len(fe) == 2:
        return _two_way(values, fe)
    rows = np.empty(int(np.max(fe[0])) + 1, dtype=np.intp)
    rows[fe[0]] = np.arange(len(values))
    values -= values[rows[fe[0]]]
    if len(fe) > 2:
        noise = np.finfo(float).eps * len(fe) * np.ptp(values, axis=0)
        # As in rank(), use the dense dummy matrix for higher-way effects.
        # Eliminate pivot rows before projection so large additive shifts
        # cancel by subtraction even when the indicators are redundant.
        design = dummies(fe)
        _, _, order = qr(design, mode="economic", pivoting=True)
        design = design[:, order[: rank(fe)]]
        previous = 1.0
        for j, col in enumerate(design.T):
            pivot = int(np.argmax(np.abs(col)))
            # Bareiss elimination keeps integral offsets exact until the
            # final division, including when the pivot is not a unit.
            divisor = col[pivot]
            for block in (values, design[:, j:]):
                block[:] = (divisor * block - col[:, None] * block[pivot]) / previous
            # A common power-of-two rescaling preserves the next quotient.
            if abs(divisor) > 2.0**256:
                design *= 2.0**-256
                values *= 2.0**-256
                divisor *= 2.0**-256
            previous = divisor
        values /= previous
        values[:, np.max(np.abs(values), axis=0) <= noise] = 0
    return values


def _two_way(values: Array, fe: tuple[Codes, ...]) -> Array:
    a = fe[0]
    size = int(np.max(a)) + 1

    # Each observation joins two levels. On a spanning forest, solve
    # offset[a] - offset[b] = value exactly by summing along parent paths.
    b = fe[1] + size
    n = int(np.max(b)) + 1
    graph = coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n))
    _, components = connected_components(graph, directed=False)
    roots = np.unique(components, return_index=True)[1]
    # A virtual root lets one traversal cover disconnected components.
    source = np.r_[a, np.full(len(roots), n)]
    target = np.r_[b, roots]
    tree = coo_matrix((np.ones(len(source)), (source, target)), shape=(n + 1, n + 1))
    order, parent = breadth_first_order(tree, n, directed=False)
    parent[n] = n
    offsets = np.zeros((n + 1, values.shape[1]))
    left = parent[a] == b
    right = parent[b] == a
    offsets[a[left]] = values[left]
    offsets[b[right]] = -values[right]
    # Double the path length each round without looping over observations.
    direct = parent.copy()
    while np.any(parent != n):
        offsets += offsets[parent]
        parent = parent[parent]
    result = values - (offsets[a] - offsets[b])
    # A small contrast triggers exact arithmetic, never automatic exclusion.
    bound = np.finfo(float).eps * n * np.max(np.abs(values), axis=0)
    for j in np.flatnonzero(np.max(np.abs(result), axis=0) <= bound):
        result[:, j] = _contrasts(values[:, j], a, b, direct, order)
    return result


def _units(value: float) -> int:
    # One unit is half the smallest subnormal, so even half-ULPs are integral.
    num, den = value.as_integer_ratio()
    return num << (1076 - den.bit_length())


def _contrasts(x: Array, a: Codes, b: Codes, parent: Codes, order: Codes) -> Array:
    """Resolve cancellation using exact dyadic contrasts along the forest."""
    offsets = [0] * len(parent)
    edges = list(zip(a.tolist(), b.tolist(), strict=True))
    units = [_units(v) for v in x]
    errors = [_units(ulp(v)) // 2 for v in x]
    radius = [0] * len(parent)
    for (i, j), value, error in zip(edges, units, errors, strict=True):
        if parent[i] == j:
            offsets[i] = value
            radius[i] = error
        elif parent[j] == i:
            offsets[j] = -value
            radius[j] = error
    for node in order:
        offsets[node] += offsets[parent[node]]
        radius[node] += radius[parent[node]]
    residual = [v - offsets[i] + offsets[j] for (i, j), v in zip(edges, units, strict=True)]
    if any(residual):
        # A single inconsistent tree cycle avoids a full negative-cycle search.
        resolved = any(
            abs(v) > radius[i] + radius[j] + e
            for (i, j), v, e in zip(edges, residual, errors, strict=True)
        )
        if resolved or not _additive(edges, residual, errors, len(parent) - 1):
            return np.array([v / (1 << 1075) for v in residual])
    return np.zeros_like(x)


def _additive(edges: list[tuple[int, int]], residual: list[int], errors: list[int], n: int) -> bool:
    """Test whether additive effects fit every observation within half an ULP."""
    # Each interval gives two difference constraints on the level offsets.
    # Bellman-Ford detects inconsistent cycles without a global scale cutoff.
    bounds = [(i, j, v + e, e - v) for (i, j), v, e in zip(edges, residual, errors, strict=True)]
    distance = [0] * n
    for _ in range(n):
        changed = False
        for i, j, upper, reverse in bounds:
            if distance[i] > distance[j] + upper:
                distance[i] = distance[j] + upper
                changed = True
            if distance[j] > distance[i] + reverse:
                distance[j] = distance[i] + reverse
                changed = True
        if not changed:
            return True
    return False
