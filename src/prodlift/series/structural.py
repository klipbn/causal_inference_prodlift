import numpy as np
from scipy.stats import t

from prodlift.core.contracts import Series
from prodlift.core.effect import Effect
from prodlift.core.registry import method
from prodlift.stats import kalman

from ._common import estimate, result


def _walk_interval(y: np.ndarray, n: int) -> tuple[float, float]:
    """Student prediction interval for the mean of a driftless Gaussian walk."""
    h = len(y) - n
    steps = np.diff(y[:n])
    # Innovation j enters h-j+1 forecasts, so sum squared weights before scaling.
    variance = (steps @ steps) / (n - 1) * (h + 1) * (2 * h + 1) / (6 * h)
    radius = float(t.ppf(0.975, n - 1) * np.sqrt(variance))
    return y[n - 1] - radius, y[n - 1] + radius


@method(
    id="series.structural",
    tier="certified",
    needs=Series,
    estimands=("ATT",),
    designs=("single_event",),
    assumptions=("series.exogenous",),
    references=("arXiv:1506.00356",),
    golden=("timeseries.local_level_with_donor_mean",),
    coverage=(
        "test_series_coverage.py::test_series_null",
        "test_series_coverage.py::test_short_structural_control",
    ),
)
def structural(series: Series, level: str = "local") -> Effect:
    """Forecast with a Gaussian state model and unaffected predictors.

    Outcome intervals condition on pre-period maximum likelihood parameters.
    For nonseasonal local controls, require rejection under both the fitted
    model and its random-walk boundary. Short histories can allocate too much
    noise to measurement error, understating uncertainty at long horizons.
    Controls constant before launch are checked but excluded from regression.

    Examples
    --------
    >>> import pandas as pd
    >>> s=Series(pd.DataFrame(dict(t=range(6),y=[1,2,1,2,4,5])),"t","y",4)
    >>> structural(s).claim.value
    'forecast'
    """

    def run(y: np.ndarray, x: np.ndarray, n: int) -> Effect:
        h = len(y) - n
        x = x[:, np.ptp(x[:n], axis=0) > 0]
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

    def diagnostic(y: np.ndarray, n: int) -> tuple[float, bool]:
        if np.ptp(y[:n]) == 0:
            gap = float((y[n:] - y[0]).mean())
            return gap, gap != 0
        test = run(y, np.empty((len(y), 0)), n)
        lo, hi = test.absolute.low, test.absolute.high
        if level == "local" and series.season is None and (lo > 0 or hi < 0):
            lower, upper = _walk_interval(y, n)
            observed = y[n:].mean()
            lo, hi = min(lo, observed - upper), max(hi, observed - lower)
        return test.absolute.value, bool(lo > 0 or hi < 0)

    return estimate(series, run, diagnostic=diagnostic)
