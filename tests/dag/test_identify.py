from prodlift.dag import Graph


def test_m_bias() -> None:
    g = Graph("U->A; U->C; V->C; V->Y; A->Y", latent=["U", "V"])
    assert g.adjustment_sets("A", "Y") == (frozenset(),)
    (check,) = g.check_adjustment("A", "Y", ["C"])
    assert (
        check.status == "fail"
        and "collider" in check.text("en")
        and "коллайдер" in check.text("ru")
    )


def test_frontdoor() -> None:
    g = Graph("U->A; U->Y; A->M; M->Y", latent=["U"])
    assert not g.adjustment_sets("A", "Y")
    assert g.frontdoor_sets("A", "Y") == ({"M"},)
    assert "mediator" in g.check_adjustment("A", "Y", ["M"])[0].text("en")
    assert not Graph("A->M; M->Y; B->Y; B->M").frontdoor_sets("A", "Y")
    assert Graph("A->M; M->Y; A->N; N->Y").frontdoor_sets("A", "Y") == ({"M", "N"},)


def test_iv() -> None:
    g = Graph("Z->A; U->A; U->Y; A->Y; W->A; W->Y", latent=["U"])
    assert g.instruments("A", "Y") == ({"Z"},)
    assert not g.adjustment_sets("A", "Y")


def test_minimal() -> None:
    g = Graph("A->Y; B->A; C->B; C->Y; D->A; D->Y")
    assert g.adjustment_sets("A", "Y") == ({"B", "D"}, {"C", "D"})


def test_parallel_colliders() -> None:
    g = Graph("U->A;U->C;V->C;V->Y;A->Y;U->D;V->D;U->W", latent=["U", "V"])
    checks = g.check_adjustment("A", "Y", ["D", "W", "C"])
    assert [c.params["node"] for c in checks] == ["C", "D"]
    for c in checks:
        assert c.status == "fail"
        assert "collider" in c.text("en") and "коллайдер" in c.text("ru")


def test_parallel_collider_chains() -> None:
    g = Graph("U->A;U->C;V->C;V->D;W->D;W->Y;U->E;V->E;V->F;W->F;U->G", latent=list("UVW"))
    for nodes in ("CD", "EF", "CDEF", "CDEFG"):
        checks = g.check_adjustment("A", "Y", list(nodes))
        assert [(c.id, c.params.get("node")) for c in checks] == [
            ("dag.collider", x) for x in nodes if x != "G"
        ]


def test_open_fork_does_not_hide_colliders() -> None:
    g = Graph("U->A;U->C;V->C;V->Y;A->Y;W->A;W->Y", latent=["U", "V"])
    assert "C" in {c.params.get("node") for c in g.check_adjustment("A", "Y", "C")}
    g = Graph("U->A;U->C;V->C;V->Y;U->D;V->D;W->A;W->Y;A->M;M->N;N->Y")
    assert {
        (c.id, c.params.get("node"))
        for c in g.check_adjustment("A", "Y", list("CDMN"))
        if "node" in c.params
    } == {
        ("dag.collider", "C"),
        ("dag.collider", "D"),
        ("dag.mediator", "M"),
        ("dag.mediator", "N"),
    }


def test_independent_forks() -> None:
    from itertools import product
    from time import perf_counter

    start = perf_counter()
    g = Graph(";".join(f"B{i}->A;C{i}->B{i};C{i}->Y" for i in range(14)))
    result = g.adjustment_sets("A", "Y")
    assert perf_counter() - start < 1
    assert len(result) == 16384
    assert set(result) == {
        frozenset(row) for row in product(*[(f"B{i}", f"C{i}") for i in range(14)])
    }


def test_random_adjustments() -> None:
    import random
    from itertools import combinations

    rng = random.Random(80)
    for _ in range(500):
        nodes = list("ABCDEFG"[: rng.randint(2, 7)])
        a, b = rng.sample(nodes, 2)
        edges = [(x, y) for x, y in combinations(nodes, 2) if rng.random() < 0.4]
        latent = {x for x in nodes if x not in (a, b) and rng.random() < 0.25}
        g = Graph(edges, nodes=nodes, latent=latent)
        back = Graph([(x, y) for x, y in edges if x != a], nodes=nodes)
        descendants = {a}
        for x, y in edges:
            if x in descendants:
                descendants.add(y)
        allowed = set(nodes) - latent - descendants - {b}
        expected: list[frozenset[str]] = []
        for size in range(len(allowed) + 1):
            for group in combinations(allowed, size):
                if back.d_separated(a, b, group) and not any(s.issubset(group) for s in expected):
                    expected.append(frozenset(group))
        assert g.adjustment_sets(a, b) == tuple(sorted(expected, key=lambda s: (len(s), sorted(s))))
