"""Graphical identification under Pearl's back-door and front-door criteria."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Iterator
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
    return _ordered(cuts(g._moral({a, b}, [a]), a, b, allowed))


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


def check(g: Graph, a: str, b: str, z: set[str]) -> tuple[Check, ...]:
    from .graph import closure

    descendants = closure(g._children, [a])
    ancestors = closure(g._parents, [b])
    checks = []
    for x in sorted(z & descendants):
        key = "dag.mediator" if x in ancestors else "dag.descendant"
        checks.append(Check(key, "fail", params={"node": x}))
    if path(g._moral(z | {a, b}, [a]), a, b, z):
        # Keep non-colliders blocked throughout. Vary only which conditioned
        # nodes activate colliders in the ancestral moral graph.
        def connected(active: set[str]) -> bool:
            return bool(path(g._moral(active | {a, b}, [a]), a, b, z))

        # Connectivity is monotone because the blocked set stays fixed.
        # Shrink to one minimal activation, then search alternatives:
        # every other minimal activation omits at least one of its nodes.
        implicated: set[str] = set()
        pending = [frozenset(z)]
        seen = set(pending)
        while pending:
            active = pending.pop()
            if active <= implicated or not connected(set(active)):
                continue
            minimal = set(active)
            for x in sorted(active):
                if connected(minimal - {x}):
                    minimal.remove(x)
            implicated.update(minimal)
            for x in sorted(minimal):
                alternative = active - {x}
                if alternative not in seen:
                    pending.append(alternative)
                    seen.add(alternative)
        for x in sorted(implicated):
            checks.append(Check("dag.collider", "fail", params={"node": x}))
        if not checks:
            checks.append(Check("dag.open", "fail", params={"a": a, "b": b}))
    return tuple(checks)
