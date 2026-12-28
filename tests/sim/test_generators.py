import numpy as np
import pytest

from prodlift import DataProblem, sim


def test_switch():
    p = sim.panel(carryover=2, switchback=True, seed=5)
    a = p.data.arrays()
    assert a.cohort is None and np.any(np.diff(a.D) < 0)
    base = sim.panel(switchback=True, seed=5).data.arrays()
    assert np.any((a.D == 0) & (a.Y != base.Y))


def test_selection():
    a = sim.panel(n=500, selection=5).data.arrays()
    assert np.corrcoef(a.covariates[..., 0].reshape(500, -1)[:, 0], a.D.sum(1))[0, 1] > 0.6


def test_delay():
    late = sim.trial(delay=10)
    assert late.truth["ATT"] < late.truth["mature_ATT"]
    assert sim.panel().data.arrays().cohort is not None


@pytest.mark.parametrize(
    "make", [sim.trial, sim.panel, sim.series, sim.cross_section, sim.threshold, sim.market]
)
def test_size(make):
    with pytest.raises(DataProblem):
        make(n=0)


def test_carryover_implies_reversals():
    sample = sim.panel(carryover=2)
    assert sample.data.arrays().cohort is None
    assert sample.truth["path_total"] > sample.truth["total"]


def test_scenarios():
    f = sim.trial(clusters=10).data.data
    assert f.groupby("cluster").d.nunique().max() == 1
    s = sim.series(violation=0.1, rho=0.7).data.data
    np.testing.assert_allclose(s.control, sim.series(rho=0.7).data.data.control * (1 + 0.1 * s.d))
    sharp = sim.threshold().data.data
    assert (sharp.d == (sharp.x >= 0)).all()
    fuzzy = sim.threshold(fuzzy=0.5).data.data
    assert 0 < fuzzy.d.sum() < sharp.d.sum()
    iv = sim.cross_section(instrument=2, heterogeneity=0.3)
    assert iv.data.instruments == ("z",) and iv.truth["LATE"] != iv.truth["ATE"]
    split = sim.market(shared_budget=False).data.data
    assert (split.y == split.split).all() and (split.y <= split.budget / 2).all()
