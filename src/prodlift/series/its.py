import numpy as np
import pandas as pd

from prodlift.core.contracts import Series
from prodlift.core.effect import Effect
from prodlift.core.errors import invalid_data
from prodlift.core.registry import method
from prodlift.stats._ar1 import contrast_error
from prodlift.stats.linear import ols

from ._common import estimate, flat_history, result


@method(
    id="series.its",
    tier="certified",
    needs=Series,
    inference="HAC",
    estimands=("ATT",),
    designs=("single_event",),
    assumptions=("series.trend",),
    references=("doi:10.1093/ije/dyw098",),
    golden=("timeseries.segmented_ols_hac2",),
    coverage=(
        "test_series_coverage.py::test_series_null",
        "test_series_coverage.py::test_short_autocorrelated_its",
    ),
)
def its(
    series: Series, *, hac_lags: int | str = "auto", level: float = 0.95, seed: int = 0
) -> Effect:
    """Estimate the average level plus slope change assuming a continuing linear trend.

    Controls are diagnostic only. Bartlett HAC follows segmented OLS, but
    it is too small for a few dozen periods. The reported error is the larger
    of HAC and the exact OLS error under first-order autocorrelation, whose
    estimate is corrected for the bias of residuals. Student quantiles use
    the effective number of observations. Strongly persistent errors still
    need a longer history.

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
        # The intercept absorbs the origin without changing the HAC contrast.
        origin = y[0]
        if flat_history(y, n):
            # Extrapolating a rounding error over a long horizon creates a spurious slope.
            y = y.copy()
            y[:n] = origin
        t = np.arange(len(y))
        design = np.c_[np.ones(len(y)), t, t >= n, np.maximum(t - n, 0)]
        fit = ols(y - origin, design, vcov=f"HAC:{lag}")
        a = np.array([0, 0, 1, (h - 1) / 2])
        hac = float(np.sqrt(max(0, a @ fit.cov @ a)))
        error, df = contrast_error(design, fit.resid, a @ np.linalg.pinv(design))
        table = pd.DataFrame(
            {"term": ["const", "t", "level_change", "slope_change"], "coef": fit.coef, "se": fit.se}
        )
        table.loc[0, "coef"] += origin
        pred = origin + fit.coef[0] + fit.coef[1] * t[n:]
        if flat_history(y, n):
            pred[:] = origin
        return result(
            series,
            "its",
            y,
            pred,
            max(hac, error),
            f"HAC:{lag}",
            df=df,
            confidence=level,
            tables={"coefficients": table},
        )

    return estimate(series, run)
