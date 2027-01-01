import random

import pytest

from prodlift import DataProblem
from prodlift.dag import Graph


@pytest.mark.parametrize("edges", ["X -> X", "X -> Y; Y -> X", "A ->", "A - B"])
def test_invalid(edges: str) -> None:
    with pytest.raises(DataProblem):
        Graph(edges)


def test_descendant() -> None:
    graph = Graph("A -> C; B -> C; C -> D")
    assert graph.d_separated("A", "B")
    assert not graph.d_separated("A", "B", ["D"])
    with pytest.raises(DataProblem):
        graph.d_separated("A", "unknown")


def test_paths() -> None:
    rng = random.Random(17)
    for _ in range(500):
        nodes = list("ABCDEFG"[: rng.randint(2, 7)])
        edges = {(x, y) for x in nodes for y in nodes if x < y and rng.random() < 0.45}
        graph = Graph(edges, nodes=nodes)
        a, b = rng.sample(nodes, 2)
        given = {x for x in nodes if x not in (a, b) and rng.random() < 0.5}
        active = given.copy()
        for x in reversed(nodes):
            if any((x, y) in edges for y in active):
                active.add(x)
        paths = [[a]]
        while paths and paths[-1][-1] != b:
            path = paths.pop()
            v = path[-1]
            for w in nodes:
                if w in path or ((v, w) not in edges and (w, v) not in edges):
                    continue
                collider = len(path) > 1 and (path[-2], v) in edges and (w, v) in edges
                if v in active if collider else v not in given:
                    paths.append([*path, w])
        assert graph.d_separated(a, b, given) == (not paths)
