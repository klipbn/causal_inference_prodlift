"""Graphical identification under Pearl's back-door and front-door criteria."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Iterator
from itertools import pairwise, product
from typing import TYPE_CHECKING

from ..core.checks import Check

if TYPE_CHECKING:
    from .graph import Adj, Graph, Sets


def path(adj: Adj, a: str, b: str, blocked: Iterable[str]) -> list[str]:
    seen = set(blocked) | {a}
    queue = deque([[a]])
    while queue:
        route = queue.popleft()
        if route[-1] == b:
            return route
        for x in sorted(adj[route[-1]] - seen):
            queue.append([*route, x])
            seen.add(x)
    return []


def cuts(adj: Adj, a: str, b: str, allowed: set[str]) -> Iterator[frozenset[str]]:
    # Any separator must hit the current open path.
    queue = deque([frozenset[str]()])
    seen = set(queue)
    found: list[frozenset[str]] = []
    while queue:
        z = queue.popleft()
        if any(s <= z for s in found):
            continue
        route = path(adj, a, b, z)
        if not route:
            found.append(z)
            yield z
        for x in sorted(allowed.intersection(route)):
            new = z.union([x])
            if new not in seen:
                queue.append(new)
                seen.add(new)


def _ordered(sets: Iterable[frozenset[str]]) -> Sets:
    return tuple(sorted(sets, key=lambda z: (len(z), sorted(z))))


def adjustment(g: Graph, a: str, b: str) -> Sets:
    from .graph import closure

    allowed = set(g.observed) - closure(g._children, [a]) - {b}
    adj = g._moral({a, b}, [a])
    if b in adj[a]:
        return ()
    # A path using an edge between two neighbours of the same endpoint
    # can always shortcut via that endpoint, even after any vertex cut.
    for endpoint in (a, b):
        for x in adj[endpoint]:
            adj[x].difference_update(adj[endpoint])
    interior = {x: ns - {a, b} for x, ns in adj.items() if x not in (a, b)}
    remaining = set(interior)
    factors = []
    while remaining:
        part = closure(interior, [remaining.pop()])
        remaining.difference_update(part)
        if not part & adj[a] or not part & adj[b]:
            continue
        local = {x: adj[x] for x in part}
        local[a], local[b] = adj[a] & part, adj[b] & part
        options = tuple(cuts(local, a, b, allowed))
        if not options:
            return ()
        factors.append(options)
    # Every path lies in one part, so minimality holds componentwise.
    return _ordered(frozenset[str]().union(*row) for row in product(*factors))


def instruments(g: Graph, a: str, b: str) -> Sets:
    from .graph import closure

    candidates = g.observed - closure(g._children, [a]) - {b}
    return _ordered(
        frozenset([v])
        for v in candidates
        if not g.d_separated(v, a) and not path(g._moral({v, b}, [a]), v, b, ())
    )


def frontdoor(g: Graph, a: str, b: str) -> Sets:
    from .graph import closure

    mediators = closure(g._children, [a]) & closure(g._parents, [b]) & g.observed - {a, b}
    if not mediators or b in g._children[a]:
        return ()
    possible = {x for x in mediators if not path(g._moral({a, x}, [a]), a, x, ())}
    valid: set[frozenset[str]] = set()
    for z in cuts(g._children, a, b, possible):
        # A remaining back-door path into a mediator may be blocked by
        # cutting outgoing edges of another mediator on that path.
        pending = [z]
        visited = set(pending)
        while pending:
            group = pending.pop()
            if any(s <= group for s in valid):
                continue
            adj = g._moral({a, b, *group}, group)
            for x in sorted(group):
                route = path(adj, x, b, [a])
                if route:
                    for v in possible.intersection(route) - group:
                        larger = group.union([v])
                        if larger not in visited:
                            visited.add(larger)
                            pending.append(larger)
                    break
            else:
                valid.add(group)
    return _ordered(z for z in valid if not any(s < z for s in valid))


def _two_arms(adj: Adj, parents: set[str], v: str, a: str, b: str) -> bool:
    """Find disjoint arms from two parents of v to distinct endpoints."""
    # Split each vertex into an entry and an exit with unit capacity.
    # Two augmentations suffice. Reverse arcs let the second reroute the first.
    residual: Adj = {"source": set(), "sink": set()}
    for x, neighbors in adj.items():
        if x == v:
            continue
        residual["+" + x] = {"-" + x}
        residual["-" + x] = {"sink"} if x in (a, b) else {"+" + y for y in neighbors if y != v}
        if x in parents:
            residual["source"].add("+" + x)
    for _ in range(2):
        route = path(residual, "source", "sink", ())
        if not route:
            return False
        for x, y in pairwise(route):
            residual[x].remove(y)
            residual[y].add(x)
    return True


def _collider_controls(g: Graph, a: str, b: str, z: set[str]) -> set[str]:
    from .graph import closure

    controls: dict[str, set[str]] = {}
    for x in z:
        for v in closure(g._parents, [x]):
            controls.setdefault(v, set()).add(x)

    # Inside ancestors of Z every collider is active. Outside, an arm
    # leaving this region must follow arrows forward to avoid a closed
    # collider. Conditioned nodes can only be traversed between parents.
    adj: Adj = {}
    for x in g.nodes:
        targets = set() if x in z else g._children[x]
        if x in controls:
            targets = targets | (g._parents[x] - z)
        adj[x] = targets
    found: set[str] = set()
    for v, nodes in controls.items():
        parents = g._parents[v] - z
        if v not in (a, b) and len(parents) >= 2 and _two_arms(adj, parents, v, a, b):
            found.update(nodes)
    return found


def check(g: Graph, a: str, b: str, z: set[str]) -> tuple[Check, ...]:
    from .graph import closure

    descendants = closure(g._children, [a])
    ancestors = closure(g._parents, [b])
    checks = []
    for x in sorted(z & descendants):
        key = "dag.mediator" if x in ancestors else "dag.descendant"
        checks.append(Check(key, "fail", params={"node": x}))
    for x in sorted(_collider_controls(g, a, b, z)):
        checks.append(Check("dag.collider", "fail", params={"node": x}))
    if not checks and path(g._moral(z | {a, b}, [a]), a, b, z):
        checks.append(Check("dag.open", "fail", params={"a": a, "b": b}))
    return tuple(checks)
