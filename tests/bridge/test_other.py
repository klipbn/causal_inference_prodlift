import sys

import pandas as pd
import pytest

import prodlift as lift
from prodlift.bridge import causal_learn, pyfixest


def test_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "pyfixest", None)
    monkeypatch.setitem(sys.modules, "causallearn.search.ConstraintBased.PC", None)
    with pytest.raises(lift.MissingExtra, match="pip install pyfixest"):
        pyfixest.feols("y ~ x", pd.DataFrame())
    with pytest.raises(lift.MissingExtra, match="pip install causal-learn"):
        causal_learn.pc(pd.DataFrame())


def test_confirm():
    pytest.importorskip("causallearn")
    cs = lift.sim.cross_section(200, seed=1).data
    with pytest.raises(lift.DataProblem):
        causal_learn.pc(cs.data[["y", "y0", "y1"]], bootstrap=4)
    g = causal_learn.pc(cs.data[["x", "d", "y"]], bootstrap=4)
    assert isinstance(g, lift.dag.Graph) and g.hypothesis
    assert "hypothesis" in str(g) and "scale" in str(g)
    assert "гипотез" in g.summary("ru") and "масштаб" in g.summary("ru")
    args = {"question": "Effect?", "assignment": "self_selected"}
    with pytest.raises(lift.DataProblem):
        lift.Study(cs, graph=g, **args)
    study = lift.Study(cs, graph=g.confirm(), **args)
    with pytest.raises(lift.DataProblem):
        study.graph = g
