import numpy as np
import pandas as pd
import pytest

import prodlift as lift
from prodlift.synth._refit import _assignments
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


def test_refitted_groups_are_independent() -> None:
    """Shifts of one donor order share most members, so few placebos would pass for many."""
    p = lift.sim.panel(90, 6, start=4, treated=30, staggered=False, seed=3).data
    a = p.arrays()
    targets = np.flatnonzero(np.nan_to_num(a.D).any(axis=1))
    groups = [set(order[:30]) for order in _assignments([a], targets, 5)]
    assert len(groups) == 60 and not set(targets) & set().union(*groups)
    shared = np.mean([len(x & y) for x, y in zip(groups[1:], groups, strict=False)])
    # Random groups of 30 among 60 donors share 15 on average.
    assert abs(shared - 15) < 1
    single = [order[0] for order in _assignments([a], targets[:1], 5)]
    assert len(set(single)) == len(single) == 60
