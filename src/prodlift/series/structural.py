import numpy as np

from prodlift.core.contracts import Series
from prodlift.core.effect import Effect
from prodlift.core.registry import method
from prodlift.stats import kalman

from ._common import estimate, result


@method(
    id="series.structural",
    tier="certified",
    needs=Series,
    estimands=("ATT",),
    designs=("single_event",),
    assumptions=("series.exogenous",),
    references=("arXiv:1506.00356",),
    golden=("timeseries.local_level_with_donor_mean",),
    coverage=("test_series_coverage.py::test_series_null",),
)
def structural(series: Series, level: str = "local") -> Effect:
    """Forecast with a Gaussian state model and unaffected predictors.

    Intervals condition on pre-period maximum likelihood parameters.

    Examples
    --------
    >>> import pandas as pd
    >>> s=Series(pd.DataFrame(dict(t=range(6),y=[1,2,1,2,4,5])),"t","y",4)
    >>> structural(s).claim.value
    'forecast'
    """

    def run(y: np.ndarray, x: np.ndarray, n: int) -> Effect:
        h = len(y) - n
        fit = kalman.fit(y[:n], x[:n], level=level, season=series.season)
        pred, scale = fit.forecast(h, x[n:])
        e = result(
            series,
            "structural",
            y,
            pred,
            fit.mean_se(h),
            "kalman",
            kalman=fit.params,
            loglike=fit.loglike,
        )
        e.tables["forecast"]["se"] = scale
        return e

    return estimate(series, run)
