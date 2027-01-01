from dataclasses import replace
from math import fsum

import numpy as np
from scipy.stats import t

from prodlift.core.checks import Check
from prodlift.core.contracts import Series
from prodlift.core.effect import Effect, Interval
from prodlift.core.errors import invalid_data
from prodlift.core.registry import method
from prodlift.stats import kalman

from ._common import estimate, flat_history, result, varying


def _prediction(y: np.ndarray, x: np.ndarray, n: int, level: str) -> tuple[float, float, int]:
    """Student pivot for independent Gaussian levels or innovations given X."""
    h = len(y) - n
    if level == "fixed":
        design = np.column_stack((np.ones(n), x[:n]))
        target = y[:n]
        exposure = np.r_[1.0, x[n:].mean(axis=0)]
        base, weight = 0.0, 1 / h
    else:
        design = np.diff(x[:n], axis=0)
        target = np.diff(y[:n])
        exposure = x[n:].mean(axis=0) - x[n - 1]
        if level == "trend":
            design = np.column_stack((design, np.ones(n - 1)))
            exposure = np.r_[exposure, (h + 1) / 2]
        # Innovation j enters h-j+1 forecasts. The drift enters every step.
        base, weight = y[n - 1], (h + 1) * (2 * h + 1) / (6 * h)
    if design.shape[1] == 1 and np.any(design):
        # A one-column least-squares projection needs no SVD. Summing in a
        # fixed order makes the interval independent of BLAS alignment.
        column = design[:, 0]
        norm = float(np.max(np.abs(column)))
        z = column / norm
        ss = fsum(z * z)
        slope = fsum(z * target) / ss
        residual = target - z * slope
        df = len(target) - 1
        offset = float(exposure[0]) / norm
        variance = fsum(residual * residual) / df * (weight + offset * offset / ss)
        return float(base + offset * slope), float(np.sqrt(variance)), df
    inverse = np.linalg.pinv(design)
    beta = inverse @ target
    residual = target - design @ beta
    df = len(target) - len(beta)
    leverage = exposure @ inverse
    variance = (residual @ residual) / df * (weight + leverage @ leverage)
    return float(base + exposure @ beta), float(np.sqrt(variance)), df


def _walk_interval(
    y: np.ndarray, n: int, x: np.ndarray | None = None, level: str = "local"
) -> tuple[float, float]:
    """Joint forecast limits including estimation of drift and predictor weights."""
    center, se, df = _prediction(y, np.empty((len(y), 0)) if x is None else x, n, level)
    radius = float(t.ppf(0.975, df) * se)
    return center - radius, center + radius


def _protect(e: Effect, y: np.ndarray, x: np.ndarray, n: int, level: str) -> Effect:
    """Take the hull of prediction intervals and require both tests to reject."""
    center, se, df = _prediction(y, x, n, level)
    gap = float(y[n:].mean() - center)
    radius = float(t.ppf((1 + e.level) / 2, df) * se)
    p = float(2 * t.sf(abs(gap) / se, df)) if se else float(gap == 0)
    a = e.absolute
    interval = Interval(a.value, min(a.low, gap - radius), max(a.high, gap + radius))
    # For opposite signs the hull contains zero at every confidence level.
    combined = max(e.p_value or 0.0, p) if a.value * gap > 0 else 1.0
    return replace(
        e,
        absolute=interval,
        total=Interval(*(v * (len(y) - n) for v in interval)),
        p_value=combined,
        inference="kalman+walk-t",
        meta={**e.meta, "walk_se": se, "walk_df": df},
    )


@method(
    id="series.structural",
    tier="certified",
    needs=Series,
    inference="kalman+walk-t",
    estimands=("ATT",),
    designs=("single_event",),
    assumptions=("series.exogenous",),
    references=("arXiv:1506.00356",),
    golden=("timeseries.local_level_with_donor_mean",),
    coverage=(
        "test_series_coverage.py::test_series_null",
        "test_series_coverage.py::test_short_structural_control",
        "test_series_coverage.py::test_short_prediction",
    ),
)
def structural(
    series: Series, *, level: str = "local", confidence: float = 0.95, seed: int = 0
) -> Effect:
    """Forecast with a Gaussian state model and unaffected predictors.

    Use level for the state model and confidence for interval coverage.
    Fixed levels use Gaussian regression with a Student prediction interval.
    For nonseasonal stochastic levels, retain the Kalman point and conditional
    SE, but include the prediction interval for a random walk with regression
    in differences (with drift for trend). The resulting test is conservative
    at this boundary. Trend and seasonal inference remains exploratory.
    Constant controls are checked separately and excluded from regression.

    Examples
    --------
    >>> import pandas as pd
    >>> s=Series(pd.DataFrame(dict(t=range(6),y=[1,2,1,2,4,5])),"t","y",4)
    >>> structural(s).claim.value
    'forecast'
    """

    def run(y: np.ndarray, x: np.ndarray, n: int) -> Effect:
        h = len(y) - n
        x = varying(x, n)
        if flat_history(y, n):
            return _constant(series, y, x, n, h, level, confidence)
        fit = kalman.fit(y[:n], x[:n], level=level, season=series.season)
        pred, scale = fit.forecast(h, x[n:])
        fixed = level == "fixed" and series.season is None
        se, df = fit.mean_se(h), np.inf
        if fixed:
            _, se, df = _prediction(y, x, n, level)
        e = result(
            series,
            "structural",
            y,
            pred,
            se,
            "regression-t" if fixed else "kalman",
            df,
            confidence=confidence,
            kalman=fit.params,
            loglike=fit.loglike,
        )
        e.tables["forecast"]["se"] = scale
        if not fixed and series.season is None:
            e = _protect(e, y, x, n, level)
        if level == "trend" or series.season is not None:
            e = e.with_checks(
                Check("series.uncalibrated", "warn", critical=True, params={"summary": True})
            )
        return e

    return estimate(series, run)


def _constant(
    series: Series, y: np.ndarray, x: np.ndarray, n: int, h: int, level: str, confidence: float
) -> Effect:
    # With no innovations the likelihood has no positive variance maximum.
    season = series.season
    if level not in ("local", "trend", "fixed"):
        raise invalid_data("level")
    if season is not None and (not isinstance(season, (int, np.integer)) or season < 2):
        raise invalid_data("season")
    if n <= (season or 1) + int(level == "trend") + x.shape[1]:
        raise invalid_data("y, X, season")
    e = result(
        series,
        "structural",
        y,
        np.full(h, y[n - 1]),
        0.0,
        "constant",
        confidence=confidence,
    )
    e.tables["forecast"]["se"] = 0.0
    return e
