import pytest

import prodlift as lift
from tests.compare import same


def test_precision() -> None:
    panel = lift.sim.panel(600, 10, start=4, rho=0.7).data
    result = lift.did.staggered_random(panel)
    assert result.se < lift.did.att_gt(panel).se
    assert same(lift.rerun(result, panel), result)


@pytest.mark.parametrize("treated", [30, 60])
def test_plan(treated: int) -> None:
    panel = lift.sim.panel(60, 8, start=2, treated=treated).data
    name = "did.staggered_random"
    study = lift.Study(panel, question="Lift?", assignment="random")
    assert study.plan().recommended == name
    study.declare(name)
    assert study.run().effect.method == name
    assert lift.Study(panel, question="Lift?", assignment="staged").plan().recommended != name


def test_single_date() -> None:
    p = lift.sim.panel(60, 8, staggered=False).data
    with pytest.raises(lift.NotIdentified):
        lift.did.staggered_random(p)
    assert lift.Study(p, question="Lift?", assignment="random").plan().recommended is None
