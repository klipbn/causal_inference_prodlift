import numpy as np
import pytest

from prodlift.uplift.select import _loss


def test_dr_loss():
    # Treated and control, p=.5, m0=1, m1=3, observed outcomes 4 and 2.
    scores = np.array([4.0, 0.0])
    loss, se = _loss(scores, np.array([1.0, 2.0]), np.array([2.0, 2.0]), np.ones(2))
    expected = 6.5
    print(loss, expected)
    assert loss == pytest.approx(expected)
    assert se == pytest.approx(2.5)
