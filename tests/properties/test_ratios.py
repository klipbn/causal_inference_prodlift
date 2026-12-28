import numpy as np
import pytest
from scipy.stats import norm

from prodlift.stats.delta import ratio, relative


def test_negative_base_and_rescaling() -> None:
    cov = np.array([[2.0, -0.6], [-0.6, 1.0]])
    for scale in [-3.0, 1.0, 100.0]:
        assert ratio(scale * 2, -5 * scale, cov * scale**2) == pytest.approx(ratio(2, -5, cov))
        ci = relative(2 * scale, -5 * scale, cov * scale**2, level=0.9)
        assert ci is not None and ci.low < ci.value == -0.4 < ci.high
        for r in ci[1:]:
            contrast = np.array([1, -r])
            assert abs(2 + 5 * r) == pytest.approx(
                norm.ppf(0.95) * np.sqrt(contrast @ cov @ contrast)
            )
