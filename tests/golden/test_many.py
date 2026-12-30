import numpy as np
import pytest
from statsmodels.stats.meta_analysis import combine_effects

import prodlift as lift


def test_hartung_knapp() -> None:
    x = np.array([-2.0, 0.0, 3.0, 5.0])
    var = np.array([1.0, 2.0, 1.0, 4.0])
    ref = combine_effects(x, var, method_re="chi2", use_t=True)
    effects = [
        lift.Effect("experiment.mean", "y", "ATE", lift.Interval(v, v - 2 * s, v + 2 * s), se=s)
        for v, s in zip(x, np.sqrt(var), strict=True)
    ]
    result = lift.meta.pool(effects)
    expected = ref.tau2
    print(result.meta["tau2"], expected)
    assert result.meta["tau2"] == pytest.approx(expected)
    assert result.meta["i2"] == pytest.approx(ref.i2)
    np.testing.assert_allclose(
        result.absolute, [ref.mean_effect_re, *ref.conf_int(use_t=True)[3]], atol=1e-10, rtol=0
    )
    shrunk = lift.experiment.shrinkage(effects)
    expected = (ref.tau2 * x + var * ref.mean_effect_re) / (var + ref.tau2)
    np.testing.assert_allclose([e.absolute.value for e in shrunk], expected, atol=1e-10, rtol=0)
