import math

import numpy as np
import pytest

from prodlift.stats.delta import ratio, relative


def test_delta_covariance() -> None:
    assert ratio(6, 2, np.array([[4, 1], [1, 1]])) == pytest.approx((3, np.sqrt(7) / 2))


@pytest.mark.parametrize("base", [0.0, 1e-8, -0.5])
def test_unbounded(base: float) -> None:
    with pytest.warns(UserWarning):
        assert relative(1, base, np.eye(2), level=0.95) is None


def test_small_df_changes_boundedness() -> None:
    assert relative(1, 2.2, np.eye(2), level=0.95) is not None
    with pytest.warns(UserWarning):
        assert relative(1, 2.2, np.eye(2), level=0.95, df=3) is None


def test_invalid_inputs() -> None:
    from prodlift.core.errors import DataProblem

    with pytest.raises(DataProblem):
        ratio(1, 0, np.eye(2))
    with pytest.raises(DataProblem):
        ratio(1, 2, [[1, 2], [2, 1]])
    with pytest.raises(DataProblem):
        relative(1, 2, np.eye(2), level=1)


@pytest.mark.parametrize("effect", [1e170, -1e170, 1e-200])
def test_fieller_fixed_numerator(effect: float) -> None:
    from scipy.stats import norm

    radius = norm.ppf(0.975) * 0.1
    bounds = sorted([effect / (1 - radius), effect / (1 + radius)])
    ci = relative(effect, 1, [[0, 0], [0, 0.01]], level=0.95)
    assert ci is not None
    assert ci[1:] == pytest.approx(bounds, rel=1e-14, abs=0)


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("den", [10.0, 1e200, 1e-200])
def test_ratio_nearly_singular_covariance(sign: int, den: float) -> None:
    c = math.nextafter(3.0, 0.0)
    _, se = ratio(sign * den, den, [[3, sign * c], [sign * c, 3]])
    assert se == pytest.approx(math.sqrt(2 * (3 - c)) / den, rel=1e-14, abs=0)


def test_subnormal_covariance() -> None:
    s = 2.0**-537
    k = s * s
    assert ratio(s, s, [[k, k], [k, 3 * k]]) == pytest.approx((1, math.sqrt(2)), rel=1e-14)
