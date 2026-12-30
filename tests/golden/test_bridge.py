import numpy as np
import pytest

from prodlift.bridge.causalpy import _predictive


def test_gaussian_predictive():
    interval, se = _predictive(np.full(3, 2.0), np.full(3, 0.5), 0.95)
    expected = 0.5
    print(se, expected)
    assert se == pytest.approx(expected)
    assert interval == pytest.approx((2.0, 1.020018007729973, 2.979981992270027), abs=1e-10)
