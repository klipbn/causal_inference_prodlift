import numpy as np

from prodlift.uplift.select import _loss


def test_common_shift():
    scores, pred, base = np.random.default_rng(1).normal(size=(3, 100))
    w = np.arange(1.0, 101.0)
    np.testing.assert_allclose(
        _loss(scores, pred, base, w), _loss(scores + 5, pred + 5, base + 5, 2 * w)
    )
