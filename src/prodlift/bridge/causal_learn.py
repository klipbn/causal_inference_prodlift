"""PC discovery with family-wise screening and bootstrap adjacency frequencies."""

from importlib import import_module
from importlib.metadata import version
from math import comb
from typing import Any

import numpy as np
import pandas as pd

from ..core.errors import DataProblem, MissingExtra, invalid_field
from ..core.i18n import tr
from ..core.registry import method
from ..dag import Graph


class Hypothesis(Graph):
    """One consistent DAG extension, including explicitly marked ambiguous pairs."""

    ambiguous: tuple[tuple[str, str], ...]
    stability: dict[tuple[str, str], float]
    meta: dict[str, Any]

    @property
    def hypothesis(self) -> bool:
        return True

    def summary(self, lang: str | None = None) -> str:
        """Show assumptions before interpreting inferred directions."""
        return tr(
            "other.warning",
            lang,
            edges=self.edges,
            ambiguous=self.ambiguous,
            stability=self.stability,
        )

    def __repr__(self) -> str:
        return self.summary()

    def confirm(self) -> Graph:
        """Accept all displayed directions after independent substantive review."""
        return Graph(self.edges, nodes=self.nodes)


def _extension(matrix: np.ndarray, names: list[str]) -> Hypothesis:
    # Dor and Tarsi: remove a sink whose undirected neighbours form a
    # clique and touch every parent. This avoids introducing new colliders.
    left = set(range(len(names)))
    edges: list[tuple[str, str]] = []
    ambiguous: list[tuple[str, str]] = []
    while left:
        for i in sorted(left):
            adjacent = {j for j in left if matrix[i, j]}
            if any(matrix[j, i] != -1 for j in adjacent):
                continue
            undirected = {j for j in adjacent if matrix[i, j] == -1}
            if any(not matrix[j, k] for j in undirected for k in adjacent - {j}):
                continue
            edges.extend((names[j], names[i]) for j in adjacent)
            ambiguous.extend((names[j], names[i]) for j in undirected)
            left.remove(i)
            break
        else:
            raise DataProblem(tr("other.conflict"))
    graph = Hypothesis(edges, nodes=names)
    graph.ambiguous = tuple(sorted(ambiguous))
    return graph


def _pc_data(data: pd.DataFrame) -> tuple[list[str], np.ndarray]:
    if not isinstance(data, pd.DataFrame) or not data.columns.is_unique or data.shape[1] < 2:
        raise invalid_field("data")
    names = list(data.columns)
    Graph([], nodes=names)
    try:
        values = data.to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise invalid_field("data") from exc
    if len(values) <= 3 or not np.isfinite(values).all() or np.any(np.ptp(values, axis=0) == 0):
        raise invalid_field("data")
    return names, values


@method(
    id="bridge.causal_learn.pc",
    needs=pd.DataFrame,
    kind="diagnostic",
    assumptions=("causal sufficiency", "faithfulness", "i.i.d. Gaussian rows"),
    references=("https://www.jmlr.org/papers/v8/kalisch07a.html", "arXiv:2102.13647"),
    coverage=("test_other_bridges.py::test_shuffled",),
)
def pc(
    data: pd.DataFrame, *, alpha: float = 0.05, bootstrap: int = 100, seed: int = 0, **params: Any
) -> Hypothesis:
    """Generate a hypothesis under sufficiency, faithfulness and independent rows.

    PC (Kalisch and Buehlmann, 2007) uses Fisher Z by default. Bonferroni
    over pairs and candidate conditioning sets controls false discoveries
    under the complete Gaussian null. For many columns this is conservative.
    Set max_k to bound the size of conditioning sets in skeleton search.
    Stability counts adjacency in row resamples regardless of orientation.
    Review ambiguous directions and scale sensitivity before calling confirm().

    Examples
    --------
    >>> d = pd.DataFrame(np.random.default_rng(2).normal(size=(100,2)),columns=["x","y"])
    >>> pc(d,bootstrap=5).hypothesis
    True
    """
    try:
        discover = import_module("causallearn.search.ConstraintBased.PC").pc
    except ImportError as exc:
        raise MissingExtra(tr("other.missing", package="causal-learn")) from exc
    if not 0 < alpha < 1 or not isinstance(bootstrap, int) or bootstrap < 1:
        raise invalid_field("alpha, bootstrap")
    names, values = _pc_data(data)
    # Count potential tests before adaptive pruning by PC.
    remaining = len(names) - 2
    depth = params.get("max_k")
    if depth is not None and (not isinstance(depth, int) or depth < 0):
        raise invalid_field("max_k")
    k = remaining if depth is None else min(depth, remaining)
    tests = comb(len(names), 2) * sum(comb(remaining, i) for i in range(k + 1))
    test_alpha = alpha / tests
    settings = {"show_progress": False, **params}

    def run(x: np.ndarray) -> np.ndarray:
        try:
            return np.asarray(discover(x, alpha=test_alpha, **settings).G.graph)
        except (ValueError, np.linalg.LinAlgError) as exc:
            raise invalid_field("data") from exc

    graph = _extension(run(values), names)
    rng = np.random.default_rng(seed)
    counts = np.zeros((len(names), len(names)), dtype=int)
    for _ in range(bootstrap):
        counts += run(values[rng.integers(len(values), size=len(values))]) != 0
    indices = {name: i for i, name in enumerate(names)}
    graph.stability = {
        (x, y): float(counts[indices[x], indices[y]] / bootstrap) for x, y in graph.edges
    }
    graph.meta = {
        "package": "causal-learn",
        "package_version": version("causal-learn"),
        "alpha": alpha,
        "test_alpha": test_alpha,
        "bootstrap": bootstrap,
        "seed": seed,
    }
    return graph


__all__ = ["Hypothesis", "pc"]
