"""Local exposure under independent Bernoulli assignment."""

from collections.abc import Callable, Hashable, Sequence
from itertools import product

import numpy as np
from scipy.sparse import csr_matrix
from scipy.stats import t

from ..core.contracts import CrossSection
from ..core.effect import Effect, Interval
from ..core.errors import DataProblem, NotIdentified
from ..core.i18n import tr
from ..core.registry import method

MappingFn = Callable[[int, tuple[int, ...]], Hashable]
ContactTable = dict[tuple[int, ...], Hashable]
NETWORK = ("interference.local_exposure",)
STAGES = ("interference.random",)


def _data(cs: CrossSection, level: float) -> tuple[np.ndarray, np.ndarray]:
    if not cs.treatment or cs.weight or not 0 < level < 1 or not len(cs.data):
        raise DataProblem(tr("interference.input"))
    z = cs.data[cs.treatment].to_numpy()
    if not np.isin(z, [0, 1]).all():
        raise DataProblem(tr("interference.input"))
    return z.astype(int), cs.data[cs.outcome].to_numpy(dtype=float)


def _effect(
    cs: CrossSection,
    name: str,
    value: float,
    var: float,
    df: float,
    level: float,
    assumptions: tuple[str, ...],
    index: int = 0,
) -> Effect:
    if var < 0 or not np.isfinite(var):
        raise NotIdentified(tr("interference.variance"))
    se = float(np.sqrt(var))
    width = float(t.ppf((1 + level) / 2, df)) * se
    network = assumptions == NETWORK
    return Effect(
        "interference.exposure" if network else "interference.two_stage",
        cs.outcome,
        name,
        Interval(float(value), float(value - width), float(value + width)),
        se=se,
        level=level,
        p_value=float(2 * t.sf(abs(value) / se, df)) if se else None,
        assumptions=assumptions,
        checks=cs.issues(),
        n={"units": len(cs.data)},
        inference="dependency_graph" if network else "cluster_t",
        meta={"index": index, "df": float(df)},
    )


def _probabilities(
    k: int,
    mapping: MappingFn,
    p: float,
    contrast: tuple[Hashable, Hashable],
    draws: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if not draws and k > 16:
        raise DataProblem(tr("interference.draws"))
    assignments = (
        rng.binomial(1, p, size=(draws, k)).tolist() if draws else product((0, 1), repeat=k)
    )
    probs = np.zeros(2)
    for row in assignments:
        label = mapping(row[0], tuple(row[1:]))
        if label in contrast:
            count = sum(row)
            probs[contrast.index(label)] += (
                1 / draws if draws else p**count * (1 - p) ** (k - count)
            )
    if np.any(probs <= 0):
        raise NotIdentified(tr("interference.support"))
    return probs


def _neighbors(graph: Sequence[Sequence[int]], n: int) -> list[tuple[int, ...]]:
    if len(graph) != n:
        raise DataProblem(tr("interference.graph"))
    result = []
    for i, row in enumerate(graph):
        if any(not isinstance(j, (int, np.integer)) or not 0 <= j < n for j in row):
            raise DataProblem(tr("interference.graph"))
        if i in row or len(set(row)) != len(row):
            raise DataProblem(tr("interference.graph"))
        result.append(tuple(row))
    return result


def _resolver(mapping: MappingFn | ContactTable) -> MappingFn:
    if callable(mapping):
        return mapping

    def lookup(own: int, peers: tuple[int, ...]) -> Hashable:
        try:
            return mapping[(own, *peers)]
        except (KeyError, TypeError) as error:
            raise DataProblem(tr("interference.support")) from error

    return lookup


def _variance(
    rows: list[tuple[int, ...]], weights: np.ndarray, y: np.ndarray, means: np.ndarray
) -> float:
    n = len(y)
    scores = weights * (y - means[:, None])
    score = scores[0] - scores[1]
    indices = [j for i, row in enumerate(rows) for j in (i, *row)]
    ptr = np.cumsum([0] + [1 + len(row) for row in rows])
    local = csr_matrix((np.ones(len(indices), bool), indices, ptr), shape=(n, n))
    overlap = local @ local.T
    return float(score @ (overlap @ score))


@method(
    id="interference.exposure",
    needs=CrossSection,
    estimands=("exposure",),
    designs=("random",),
    assumptions=NETWORK,
    references=("arXiv:1305.6156",),
    tier="validated",
    coverage=("test_interference.py::test_exposure",),
)
def exposure(
    cs: CrossSection,
    graph: Sequence[Sequence[int]],
    mapping: MappingFn | ContactTable,
    design: float,
    *,
    contrast: tuple[Hashable, Hashable] = (1, 0),
    draws: int = 0,
    seed: int = 0,
    level: float = 0.95,
) -> Effect:
    """Contrast two exposure means with normalized inverse probability weights.

    Following Aronow and Samii (arXiv:1305.6156), assume independent
    Bernoulli(design) draws and a correct local exposure map. Pass adjacency
    lists of row positions and a pure mapping(own, neighbor_tuple). For JSON
    replay use a dictionary keyed by (own, *neighbors) instead of a callable.
    Enumerate
    by degree with draws=0 or simulate local patterns with draws>0. Simulation
    error is excluded from inference. The sandwich sums score products over
    overlapping closed neighborhoods and requires sparse local dependence.

    Examples
    --------
    >>> import pandas as pd
    >>> cs = CrossSection(pd.DataFrame(dict(y=[1,2,3,4],z=[0,0,1,1])), "y","z")
    >>> exposure(cs,[[]]*4,lambda z, peers: z,.5).absolute.value
    2.0
    """
    z, y = _data(cs, level)
    n = len(z)
    if (
        not 0 < design < 1
        or len(set(contrast)) != 2
        or len(contrast) != 2
        or draws < 0
        or not isinstance(draws, int)
    ):
        raise DataProblem(tr("interference.input"))
    rows = _neighbors(graph, n)
    resolve = _resolver(mapping)
    rng = np.random.default_rng(seed)
    probs = {
        k: _probabilities(k + 1, resolve, design, contrast, draws, rng)
        for k in sorted({len(row) for row in rows})
    }
    weights = np.zeros((2, n))
    values = z.tolist()
    for i, row in enumerate(rows):
        label = resolve(values[i], tuple(values[j] for j in row))
        if label in contrast:
            arm = contrast.index(label)
            weights[arm, i] = 1 / probs[len(row)][arm]
    counts = np.count_nonzero(weights, axis=1)
    if min(counts) < 2:
        raise NotIdentified(tr("interference.support"))
    weights /= weights.sum(axis=1, keepdims=True)
    means = (weights * y).sum(axis=1)
    var = _variance(rows, weights, y, means)
    return _effect(cs, "exposure", means[0] - means[1], var, min(counts) - 1, level, NETWORK)
