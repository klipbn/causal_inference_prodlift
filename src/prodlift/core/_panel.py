"""Dense views of observed panel cells."""

import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from ._tables import invalid, time_axis
from .errors import DataProblem
from .i18n import tr

if TYPE_CHECKING:
    from .contracts import Panel

Float = NDArray[np.float64]
LARGE_ROWS = 20_000_000


def advise_memory(data: pd.DataFrame, operation: str) -> None:
    """Allow callers to interrupt before sorting or allocating dense arrays."""
    if isinstance(data, pd.DataFrame) and len(data) >= LARGE_ROWS:
        warnings.warn(tr("data.large_panel", rows=len(data), operation=operation), stacklevel=3)


@dataclass(frozen=True)
class PanelArrays:
    """Unit-major matrices. Missing observations are NaN."""

    Y: Float
    D: Float
    weights: Float
    covariates: Float
    units: NDArray[Any]
    periods: NDArray[Any]
    clusters: NDArray[Any]
    cohort: NDArray[Any] | None
    launch: NDArray[np.bool_]


def scale(values: pd.Series) -> NDArray[Any]:
    if pd.api.types.is_datetime64_any_dtype(values):
        return np.asarray(values.dt.as_unit("ns").astype("int64"))
    if isinstance(values.dtype, pd.PeriodDtype):
        return np.asarray(values.astype("int64"))
    if pd.api.types.is_integer_dtype(values):
        dtype = np.uint64 if pd.api.types.is_unsigned_integer_dtype(values) else np.int64
        return np.asarray(values.to_numpy(dtype=dtype, na_value=0))
    try:
        return np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise invalid(values.name) from exc


def with_infinity(values: NDArray[Any], never: NDArray[np.bool_]) -> NDArray[Any]:
    # Python integers can share an array with infinity without rounding nanoseconds.
    if values.dtype.kind in "iu" and (values.max() >= 2**53 or values.min() <= -(2**53)):
        values = values.astype(object)
    return np.where(never, np.inf, values)


def exposure(p: "Panel", df: pd.DataFrame) -> tuple[Float, NDArray[Any] | None]:
    time = scale(df[p.time])
    if not np.isfinite(time).all():
        raise invalid(p.time)
    if p.cohort is not None:
        if p.cohort not in df:
            raise invalid(p.cohort)
        col = df[p.cohort]
        never = col.isna().to_numpy()
        if not (pd.api.types.is_datetime64_any_dtype(col) or isinstance(col.dtype, pd.PeriodDtype)):
            never = never | col.isin([0, "0", "", np.inf]).to_numpy()
        if never.all():
            g = np.full(len(col), np.inf)
        else:
            active = time_axis(col.loc[~never], df[p.time])
            if active.isna().any():
                raise invalid(p.cohort)
            raw = scale(active)
            full = np.zeros(len(df), dtype=raw.dtype)
            full[~never] = raw
            if pd.api.types.is_numeric_dtype(active):
                never = never | (full == 0)
            g = with_infinity(full, never)
        if np.any((df[p.unit].values[1:] == df[p.unit].values[:-1]) & (g[1:] != g[:-1])):
            raise invalid(p.cohort)
        return (time >= g).astype(float), g
    assert p.treated is not None
    d = df[p.treated].to_numpy(dtype=float)
    if not ((d == 0) | (d == 1)).all():
        raise invalid(p.treated)
    if np.any((df[p.unit].values[1:] == df[p.unit].values[:-1]) & (d[1:] < d[:-1])):
        return d, None
    return d, with_infinity(time, d == 0)


def dense(p: "Panel") -> PanelArrays:
    df = p.data
    i, u = pd.factorize(df[p.unit], sort=True)
    j, t = pd.factorize(df[p.time], sort=True)
    shape = (len(u), len(t))

    def matrix(values: Any) -> Float:
        a = np.full(shape, np.nan)
        a[i, j] = values
        return a

    d, g = exposure(p, df)
    cohort = None
    launch = np.zeros(shape, dtype=bool)
    if g is not None and (p.cohort is not None or p._onsets is not None):
        if p._onsets is None:
            cohort = np.full(len(u), np.inf, dtype=g.dtype)
            np.minimum.at(cohort, i, g)
        else:
            cohort = p._onsets.reindex(u).to_numpy()
        if p.cohort_meaning == "includes_launch":
            launch[i, j] = scale(df[p.time]) == cohort[i]
    y = matrix(df[p.outcome])
    w = matrix(df[p.weight] if p.weight else 1.0)
    if p.denominator:
        n = matrix(df[p.denominator])
        y /= n
        w *= n
    x = np.full((*shape, len(p.covariates)), np.nan)
    if p.covariates:
        x[i, j] = df[list(p.covariates)].values
    clusters = df.drop_duplicates(p.unit)[p.cluster or p.unit].to_numpy()
    return PanelArrays(
        y, matrix(d), w, x, np.asarray(u), scale(pd.Series(t)), clusters, cohort, launch
    )


def random_waves(a: PanelArrays) -> bool:
    """Check support for unit-randomized, irreversible adoption."""
    if (
        not np.isfinite(a.Y).all()
        or not np.isfinite(a.D).all()
        or a.launch.any()
        or np.any(np.diff(a.D, axis=1) < 0)
        or not np.all(a.weights == a.weights.flat[0])
        or len(pd.unique(a.clusters)) != len(a.units)
    ):
        return False
    onset = np.where(a.D.any(axis=1), a.D.argmax(axis=1), len(a.periods))
    dates, counts = np.unique(onset, return_counts=True)
    return bool((dates < len(a.periods)).sum() >= 2 and np.all(counts >= 2))


@dataclass(frozen=True)
class _History:
    derived: bool
    excluded: pd.Index
    cutoff: Any
    label: Any
    launch: int | float
    onsets: pd.Series | None
    exposure: tuple[str, str, str | None, str | None]


def panel_history(panel: "Panel", df: pd.DataFrame) -> tuple[pd.DataFrame, _History]:
    """Preserve launch and calibration dates across windows and repeated fits."""
    history = panel._history
    key = (panel.unit, panel.time, panel.cohort, panel.treated)
    observed = pd.Index(df[panel.time].unique()).sort_values()
    periods, cutoff = observed, observed.min()
    excluded = missing = observed[:0]
    derived = panel.maturity is not None
    if history and history.derived and history.exposure[:2] == key[:2]:
        derived = True
        # A placebo changes exposure, but cannot move the calibration date.
        if history.exposure == key:
            object.__setattr__(panel, "_launch_label", history.label)
            object.__setattr__(panel, "_first_launch", history.launch)
            object.__setattr__(panel, "_onsets", history.onsets)
        cutoff = history.cutoff
        missing = history.excluded.difference(observed)
        if panel.maturity_mode == "drop":
            periods = observed.union(missing)

    # A window remembers excluded dates, but cannot reconstruct their outcomes.
    if len(missing) and (panel.maturity is None or panel.maturity_mode == "correct"):
        raise DataProblem(tr("delay.original"))
    if panel.maturity is not None:
        excluded = panel._mature(periods, cutoff)
        if len(missing.difference(excluded)):
            raise DataProblem(tr("delay.original"))
        if len(excluded):
            df = df.loc[~df[panel.time].isin(excluded)]
    return df, _History(
        derived,
        excluded,
        cutoff,
        panel._launch_label,
        panel._first_launch,
        panel._onsets,
        key,
    )
