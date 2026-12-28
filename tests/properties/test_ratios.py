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


@pytest.mark.parametrize("scale", [1e-100, 1e100])
def test_fieller_extreme_rescaling(scale: float) -> None:
    expected = relative(1, 3, np.eye(2), level=0.95)
    assert expected is not None
    with np.errstate(over="raise", invalid="raise"):
        actual = relative(scale, 3 * scale, np.eye(2) * scale**2, level=0.95)
    assert actual == pytest.approx(expected, rel=1e-13)


@pytest.mark.parametrize("value", [1e160, -1e160, 1e-180])
def test_ratio_denominator_uncertainty(value: float) -> None:
    with np.errstate(over="raise", invalid="raise"):
        _, se = ratio(value, 1, [[1 if abs(value) > 1 else 0, 0], [0, 0.01]])
    assert se == pytest.approx(abs(value) * 0.1, rel=1e-14, abs=0)


def test_ratio_scales_before_overflowing_product() -> None:
    value, se = ratio(1e308, 1e100, [[0, 0], [0, 1e300]])
    assert (value, se) == pytest.approx((1e208, 1e258), rel=1e-14)


def test_ratio_preserves_denominator_uncertainty_before_division() -> None:
    expected = pytest.approx((1e-200, 1e-250), rel=1e-14, abs=0)
    assert ratio(1e-200, 1, [[0, 0], [0, 1e-100]]) == expected
    assert ratio(1e-300, 1e-100, [[0, 0], [0, 1e-300]]) == expected


def test_ratio_se_survives_underflow_of_point_estimate() -> None:
    value, se = ratio(1e-300, 1e50, [[0, 0], [0, 1e300]])
    assert value == 0
    assert se == pytest.approx(1e-250, rel=1e-14, abs=0)
