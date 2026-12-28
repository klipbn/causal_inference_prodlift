import numpy as np
import pandas as pd

from prodlift.core.contracts import Series
from prodlift.core.effect import Effect
from prodlift.core.errors import invalid_data
from prodlift.core.registry import method
from prodlift.stats.linear import ols

from ._common import estimate, result


@method(
    id="series.its",
    tier="certified",
    needs=Series,
    estimands=("ATT",),
    designs=("single_event",),
    assumptions=("series.trend",),
    references=("doi:10.1093/ije/dyw098",),
    golden=("timeseries.segmented_ols_hac2",),
    coverage=("test_series_coverage.py::test_series_null",),
)
def its(series: Series, hac_lags: int | str = "auto") -> Effect:
    """Estimate the average level plus slope change assuming a continuing linear trend.

    Controls are diagnostic only. Bartlett HAC follows segmented OLS.

    Examples
    --------
    >>> s=Series(pd.DataFrame(dict(t=range(8),y=[1,2,3,4,7,8,9,10])),"t","y",4)
    >>> round(its(s).absolute.value)
    2
    """

    def run(y: np.ndarray, x: np.ndarray, n: int) -> Effect:
        h = len(y) - n
        lag = int(4 * (len(y) / 100) ** (2 / 9)) if hac_lags == "auto" else hac_lags
        if min(n, h) < 2 or len(y) <= 4 or not isinstance(lag, int) or not 0 <= lag < len(y):
            raise invalid_data("start, hac_lags")
        t = np.arange(len(y))
        fit = ols(y, np.c_[np.ones(len(y)), t, t >= n, np.maximum(t - n, 0)], vcov=f"HAC:{lag}")
        a = np.array([0, 0, 1, (h - 1) / 2])
        se = float(np.sqrt(max(0, a @ fit.cov @ a)))
        table = pd.DataFrame(
            {"term": ["const", "t", "level_change", "slope_change"], "coef": fit.coef, "se": fit.se}
        )
        pred = fit.coef[0] + fit.coef[1] * t[n:]
        return result(series, "its", y, pred, se, f"HAC:{lag}", tables={"coefficients": table})

    return estimate(series, run)
