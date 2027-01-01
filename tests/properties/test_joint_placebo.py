import pandas as pd
import pytest

import prodlift as lift
from prodlift.synth.sdid import _exact_count


def test_joint_budget() -> None:
    assert _exact_count(45, [2], 39) == 990
    assert _exact_count(46, [2], 39) == 0
    assert _exact_count(46, [2], 1035) == 1035
    assert _exact_count(199, [99], 39) == 0


@pytest.mark.parametrize(("donors", "treated"), [(15, 5), (199, 99)])
def test_sample_joint_placebos(donors: int, treated: int) -> None:
    # Guard against allocating the entire assignment space on regression.
    assert _exact_count(donors, [treated], 39) == 0
    p = lift.sim.panel(
        n=donors + treated, periods=20, start=15, treated=treated, staggered=False
    ).data
    a = lift.synth.sdid(p, draws=39, seed=17)
    b = lift.synth.sdid(p, draws=39, seed=17)
    assert a.meta["min_p_value"] == 1 / 40
    assert len(a.tables["placebo"]) == 39
    pd.testing.assert_frame_equal(a.tables["placebo"], b.tables["placebo"])
