import numpy as np
import pytest

from prodlift.bridge.causalpy import _predictive


def test_shift_and_total_variance():
    gaps = np.array([-2.0, 0.3, 1.0])
    sigma = np.array([0.2, 0.8, 0.5])
    base, se = _predictive(gaps, sigma, 0.9)
    shifted, sd = _predictive(gaps + 7, sigma, 0.9)
    np.testing.assert_allclose(shifted, np.asarray(base) + 7)
    assert sd == pytest.approx(se)
    assert se**2 == pytest.approx(np.var(gaps) + np.mean(sigma**2))
