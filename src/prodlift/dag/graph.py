"""DAG queries via ancestral moralization (Lauritzen et al., 1990)."""

from collections.abc import Iterable
from graphlib import CycleError, TopologicalSorter
from itertools import combinations

import pandas as pd

from ..core.checks import Check
from ..core.errors import DataProblem
from ..core.i18n import tr
from ..core.registry import method
from . import identify
from .implications import Independence, implications, test_data

Adj = dict[str, set[str]]
Sets = tuple[frozenset[str], ...]


def _parse(edges: str | Iterable[tuple[str, str]]) -> set[tuple[str, str]]:
    result = set()
    if isinstance(edges, str):
        edges_raw = [
            tuple(x.strip() for x in part.split("->")) for part in edges.split(";") if part.strip()
        ]
    else:
        edges_raw = list(edges)
    for pair in edges_raw:
        if (
            isinstance(pair, str)
            or len(pair) != 2
            or not all(isinstance(x, str) and x.isidentifier() for x in pair)
        ):
            raise DataProblem(tr("dag.invalid"))
        result.add((pair[0], pair[1]))
    return result


def closure(adj: Adj, starts: Iterable[str]) -> set[str]:
    seen = set(starts)
    queue = list(seen)
    while queue:
        v = queue.pop()
        queue.extend(adj[v] - seen)
        seen.update(adj[v])
    return seen


class Graph:
    """A causal DAG with optional explicit latent and isolated nodes.

    Assumes the causal Markov property. Use latent for unmeasured variables.
    Identification follows Pearl, Causality (2009), chapter 3.

    Examples
    --------
    >>> g = Graph("X -> A; X -> Y; A -> Y")
    >>> g.adjustment_sets("A", "Y")
    (frozenset({'X'}),)
    """

    def __init__(
        self,
        edges: str | Iterable[tuple[str, str]],
        *,
        latent: Iterable[str] = (),
        nodes: Iterable[str] = (),
    ) -> None:
        pairs = _parse(edges)
        self.edges = tuple(sorted(pairs))
        self.nodes = frozenset(nodes).union(x for pair in pairs for x in pair)
        self.latent = frozenset([latent] if isinstance(latent, str) else latent)
        if not self.latent <= self.nodes or any(
            not isinstance(x, str) or not x.isidentifier() for x in self.nodes
        ):
            raise DataProblem(tr("dag.invalid"))
        self.observed = self.nodes - self.latent
        self._parents: Adj = {x: set() for x in sorted(self.nodes)}
        self._children: Adj = {x: set() for x in self._parents}
        for x, y in pairs:
            self._parents[y].add(x)
            self._children[x].add(y)
        try:
            self._order = tuple(TopologicalSorter(self._parents).static_order())
        except CycleError as exc:
            raise DataProblem(tr("dag.invalid")) from exc

    def _validate(
        self, a: str, b: str, given: Iterable[str] = (), *, observed: bool = True
    ) -> set[str]:
        z = {given} if isinstance(given, str) else set(given)
        if (
            a == b
            or z & {a, b}
            or not z.union({a, b}) <= (self.observed if observed else self.nodes)
        ):
            raise DataProblem(tr("dag.query"))
        return z

    def _moral(self, targets: set[str], cut: Iterable[str] = ()) -> Adj:
        blocked = set(cut)
        parents = {x: p - blocked for x, p in self._parents.items()}
        adj: Adj = {x: set() for x in closure(parents, targets)}
        for x in adj:
            for u, v in combinations(parents[x] | {x}, 2):
                adj[u].add(v)
                adj[v].add(u)
        return adj

    def d_separated(self, a: str, b: str, given: Iterable[str] = ()) -> bool:
        """Check separation, allowing queries about latent nodes."""
        z = self._validate(a, b, given, observed=False)
        return not identify.path(self._moral(z | {a, b}), a, b, z)

    def adjustment_sets(self, treatment: str, outcome: str) -> Sets:
        """Enumerate minimal observed back-door sets for the total effect.

        The complete result can contain exponentially many sets, requiring
        exponential time and memory even for independent paths.
        """
        self._validate(treatment, outcome)
        return identify.adjustment(self, treatment, outcome)

    def frontdoor_sets(self, treatment: str, outcome: str) -> Sets:
        """Find minimal front-door sets of observed mediators."""
        self._validate(treatment, outcome)
        return identify.frontdoor(self, treatment, outcome)

    def instruments(self, treatment: str, outcome: str) -> Sets:
        """Return singleton unconditional graphical IVs, assuming faithfulness."""
        self._validate(treatment, outcome)
        return identify.instruments(self, treatment, outcome)

    def check_adjustment(
        self, treatment: str, outcome: str, given: Iterable[str]
    ) -> tuple[Check, ...]:
        """Explain violations of Pearl's back-door criterion."""
        z = self._validate(treatment, outcome, given)
        return identify.check(self, treatment, outcome, z)

    def implications(self) -> tuple[Independence, ...]:
        """Return observable pairwise Markov restrictions."""
        return implications(self)

    def test(self, data: pd.DataFrame) -> tuple[Check, ...]:
        """Test implications under iid Gaussian sampling with Holm correction."""
        return test(self, data)


@method(
    id="dag.test",
    needs=Graph,
    kind="diagnostic",
    assumptions=("iid Gaussian observations", "causal Markov property"),
    references=("https://www.jstor.org/stable/4615733", "doi:10.1007/978-1-4612-4380-9"),
    tier="validated",
    coverage=("test_dag.py::test_family_error",),
)
def test(graph: Graph, data: pd.DataFrame) -> tuple[Check, ...]:
    """Test Gaussian partial correlations using Student tails and Holm FWER control.

    Non-rejection alone cannot establish independence or validate the DAG.

    Examples
    --------
    >>> test(Graph("A -> B"), pd.DataFrame({"A": [1], "B": [2]}))
    ()
    """
    return test_data(graph.implications(), data)
