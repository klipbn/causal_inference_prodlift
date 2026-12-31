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
    original = values.copy() if len(fe) > 2 else values
    rows = np.empty(int(np.max(fe[0])) + 1, dtype=np.intp)
    rows[fe[0]] = np.arange(len(values))
    values -= values[rows[fe[0]]]
    if len(fe) > 2:
        scale = np.max(np.abs(original), axis=0)
        # As in rank(), use the dense dummy matrix for higher-way effects.
        # Eliminate pivot rows before projection so large additive shifts
        # cancel by subtraction even when the indicators are redundant.
        design = dummies(fe)
        _, _, order = qr(design, mode="economic", pivoting=True)
        design = design[:, order[: rank(fe)]]
        basis = design.copy()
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
        for j in _sensitive(values, scale, len(fe)):
            values[:, j] = _exact_multi(original[:, j], basis, len(fe))
    return values


def _sensitive(result: Array, scale: Array, steps: int) -> Codes:
    # Recompute when subtraction can cost half the significand or more.
    eps = np.finfo(float).eps
    bound = max(np.sqrt(eps), eps * steps) * scale
    return np.flatnonzero((scale > 0) & (np.max(np.abs(result), axis=0) <= bound))


def _exact_multi(x: Array, basis: Array, ways: int) -> Array:
    """Compute exact contrasts against independent rows of the dummy matrix."""
    n, k = basis.shape
    design = basis.astype(int).astype(object)
    # Track the pivot observations' contributions to each contrast, so that
    # rounding in an unrelated group cannot erase a small local interaction.
    weights = np.zeros((n, k), dtype=object)
    pivots = np.empty(k, dtype=np.intp)
    previous = 1
    for j, col in enumerate(design.T):
        candidates = np.flatnonzero(col)
        pivot = candidates[np.argmin(np.abs(x[candidates]))]
        pivots[j] = pivot
        divisor = col[pivot]
        weights[pivot, j] = previous
        for block in (weights[:, : j + 1], design[:, j:]):
            block[:] = (divisor * block - col[:, None] * block[pivot]) // previous
        previous = divisor
    units = np.array([_units(v) for v in x], dtype=object)
    errors = np.array([_units(ulp(v)) // 2 for v in x], dtype=object)
    residual = previous * units + weights @ units[pivots]
    radius = abs(previous) * errors + np.abs(weights) @ errors[pivots]
    residual[pivots] = 0
    # Sums of several effects may already include rounding from intermediate
    # additions. Retain the conservative spread bound for such columns.
    # On a common binary grid, integer differences need no such allowance.
    step = 1 << max(1, max(map(abs, units)).bit_length() - 53)
    if any(v % step for v in units):
        noise = ways * (max(units) - min(units)) * abs(previous) // (1 << 52)
        # Contrasts entirely outside large offsets have their own error scale.
        small = np.abs(x) <= np.sqrt(np.finfo(float).eps) * np.max(np.abs(x))
        local = small & ~np.any(weights[:, ~small[pivots]], axis=1)
        if np.any(local):
            subset = units[small]
            local_noise = ways * (max(subset) - min(subset)) * abs(previous) // (1 << 52)
            radius[local] = np.maximum(radius[local], local_noise)
        radius[~local] = np.maximum(radius[~local], noise)
    if not np.any(np.abs(residual) > radius):
        return np.zeros_like(x)
    return np.asarray(residual / (previous << 1075), dtype=float)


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
    for j in _sensitive(result, np.max(np.abs(values), axis=0), n):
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
