"""Graphical identification under Pearl's back-door and front-door criteria."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Iterator
from itertools import product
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


def _collider_controls(g: Graph, a: str, b: str, z: set[str]) -> set[str]:
    from .graph import closure

    parents = {x: ps - {a} for x, ps in g._parents.items()}
    controls: dict[str, set[str]] = {}
    for x in z:
        for v in closure(parents, [x]):
            if v != b and len(parents[v]) >= 2:
                controls.setdefault(v, set()).add(x)
    if not controls:
        return set()

    # Trace simple active paths. Another open path can mask a collider
    # in a global connectivity test, even when the paths share vertices.
    neighbors = {x: ps | (g._children[x] if x != a else set()) for x, ps in parents.items()}
    possible = set.union(*controls.values())
    found: set[str] = set()
    stack = [([a], set[str]())]
    while stack and found != possible:
        route, activated = stack.pop()
        v = route[-1]
        if v == b:
            found.update(activated)
            continue
        for w in neighbors[v].difference(route):
            collider = len(route) > 1 and route[-2] in parents[v] and w in parents[v]
            if collider:
                if v in controls:
                    stack.append(([*route, w], activated | controls[v]))
            elif v not in z:
                stack.append(([*route, w], activated))
    return found


def check(g: Graph, a: str, b: str, z: set[str]) -> tuple[Check, ...]:
    from .graph import closure

    descendants = closure(g._children, [a])
    ancestors = closure(g._parents, [b])
    checks = []
    for x in sorted(z & descendants):
        key = "dag.mediator" if x in ancestors else "dag.descendant"
        checks.append(Check(key, "fail", params={"node": x}))
    if path(g._moral(z | {a, b}, [a]), a, b, z):
        for x in sorted(_collider_controls(g, a, b, z)):
            checks.append(Check("dag.collider", "fail", params={"node": x}))
        if not checks:
            checks.append(Check("dag.open", "fail", params={"a": a, "b": b}))
    return tuple(checks)
