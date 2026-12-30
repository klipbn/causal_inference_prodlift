import numpy as np
import pandas as pd
import pytest

from prodlift import CrossSection, Study
from prodlift.core.errors import DataProblem
from prodlift.dag import Graph


def study(graph: Graph, *controls: str) -> Study:
    rng = np.random.default_rng(1)
    x, m, y = rng.normal(size=(3, 200))
    frame = pd.DataFrame({"X": x, "M": m, "Y": y + x, "A": rng.binomial(1, 0.5, len(x))})
    return Study(
        CrossSection(frame, "Y", "A", controls),
        question="Effect?",
        assignment="self_selected",
        graph=graph,
    )


def test_mediator() -> None:
    plan = study(Graph("X->A; X->Y; A->M; M->Y"), "M").plan()
    warning = next(c for c in plan.checks if c.id == "dag.mediator")
    assert warning.status == "warn" and warning.params["node"] == "M"
    assert plan.adjustment_sets == (frozenset({"X"}),)


@pytest.mark.parametrize("latent", [(), ("U",)])
def test_missing(latent: tuple[str, ...]) -> None:
    s = study(Graph("U->A; U->Y; A->Y", latent=latent), "X")
    plan = s.plan()
    obs = plan.table[plan.table.method.str.startswith("obs.")]
    assert len(obs) and set(obs.status) == {"excluded"}
    assert any("U" in reason for reason in plan.missing)
    with pytest.raises(DataProblem, match="U"):
        s.explore("obs.aipw")


def test_observed_and_rejected() -> None:
    s = study(Graph("X->A; X->Y; A->Y"), "X")
    assert s.plan().recommended == "obs.aipw"
    s.graph = Graph("X->A; A->Y")
    plan = s.plan()
    assert plan.adjustment_sets == (frozenset(),)
    assert any(
        c.status == "fail" and "X" in c.text("ru") and "Y" in c.text("en") for c in plan.checks
    )
