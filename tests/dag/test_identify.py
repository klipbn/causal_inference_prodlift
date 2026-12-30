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
