import numpy as np
import pandas as pd

from prodlift.core.contracts import Series
from prodlift.core.effect import Effect
from prodlift.core.errors import invalid_data
from prodlift.core.registry import method
from prodlift.stats.linear import LinearFit, ols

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
    coverage=("test_series_coverage.py::test_series_null",),
)
def its(
    series: Series, *, hac_lags: int | str = "auto", level: float = 0.95, seed: int = 0
) -> Effect:
    """Estimate the average level plus slope change assuming a continuing linear trend.

    Controls are diagnostic only. Bartlett HAC follows segmented OLS.
    For control checks, assume stationary errors and bound the variance
    of the post mean from below by its pre-period Bartlett estimate.
    Also retain the pooled iid Student interval as a minimum width for
    the full contrast when detrending leaves few residuals.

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
        control = bool(series.controls) and not x.shape[1]
        # The intercept absorbs the origin without changing the HAC contrast.
        origin = y[0]
        if flat_history(y, n):
            # Extrapolating a rounding error over a long horizon creates a spurious slope.
            y = y.copy()
            y[:n] = origin
        t = np.arange(len(y))
        fit = ols(
            y - origin, np.c_[np.ones(len(y)), t, t >= n, np.maximum(t - n, 0)], vcov=f"HAC:{lag}"
        )
        a = np.array([0, 0, 1, (h - 1) / 2])
        se = float(np.sqrt(max(0, a @ fit.cov @ a)))
        se, df = _contrast_error(fit, y, n, h, lag, control, se)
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
            se,
            f"HAC:{lag}",
            df=df,
            confidence=level,
            tables={"coefficients": table},
        )

    return estimate(series, run)


def _contrast_error(
    fit: LinearFit, y: np.ndarray, n: int, h: int, lag: int, control: bool, se: float
) -> tuple[float, float]:
    df = np.inf
    if control:
        # Post mean minus the pre line evaluated at the post midpoint.
        # The two midpoints are (n+h)/2 apart and pre Sxx = n(n²-1)/12.
        df = len(y) - 4
        leverage = 1 / h + 1 / n + 3 * (n + h) ** 2 / (n * (n**2 - 1))
        se = max(se, float(np.sqrt(leverage * (fit.resid @ fit.resid) / df)))
    if control and n > 2:
        # Fitting both post coefficients can exhaust a short segment.
        # Estimate the noise of an h-period mean from pre residuals too.
        r = fit.resid[:n]
        variance = float(r @ r)
        for j in range(1, min(n, h, lag + 1)):
            variance += 2 * (1 - j / (lag + 1)) * (1 - j / h) * float(r[j:] @ r[:-j])
        # Include uncertainty in the extrapolated pre-period trend.
        trend = np.array([1, n + (h - 1) / 2])
        variance = variance / ((n - 2) * h) + float(trend @ fit.cov[:2, :2] @ trend)
        se = max(se, float(np.sqrt(max(0.0, variance))))
    return se, df
