"""Exposure-age standardization for delayed outcomes."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import accumulate
from numbers import Integral
from typing import Any

import numpy as np
import pandas as pd

from ..core.checks import Check
from ..core.effect import Interval
from ..core.errors import DataProblem, NotIdentified
from ..core.i18n import tr
from ..core.registry import method


@dataclass(frozen=True)
class Maturity:
    """Horizon mean or second minus first arm in sorted order, with a 95% CI.

    The table is indexed by cohort (and variant for A/B). Age counts closed
    days, capped at H. Share is cumulative expected value divided by final
    value, undefined for zero totals. Ready dates use the first closed day
    reaching 95%. Negative events can make shares exceed one.
    """

    table: pd.DataFrame
    at_risk: pd.Series
    matured: Interval
    se: float
    checks: tuple[Check, ...]

    @property
    def share(self) -> pd.Series:
        return self.table["share"]

    @property
    def ready_at(self) -> pd.Series:
        return self.table["ready_at"]

    def summary(self, lang: str | None = None) -> str:
        """Report the horizon estimate and any diagnostic warnings."""
        return "\n".join(
            [
                tr("maturity.result", lang, **self.matured._asdict()),
                *(x.text(lang) for x in self.checks),
            ]
        )


def _require(ok: Any) -> None:
    if not ok:
        raise DataProblem(tr("maturity.input"))


def _numbers(s: pd.Series) -> np.ndarray[Any, Any]:
    try:
        x = s.to_numpy(dtype=float, na_value=np.nan)
    except (ValueError, TypeError) as exc:
        raise DataProblem(tr("maturity.input")) from exc
    _require(np.isfinite(x).all())
    return np.asarray(x)


def _days(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s):
        x = _numbers(s)
        _require((x == np.floor(x)).all())
        return pd.Series(x.astype(np.int64), index=s.index)
    try:
        dates = pd.to_datetime(s, format="mixed")
        _require(dates.notna().all())
        return dates.dt.tz_localize(None).dt.normalize()
    except (ValueError, TypeError, AttributeError) as exc:
        raise DataProblem(tr("maturity.input")) from exc


def _diff(end: pd.Series, start: pd.Series) -> np.ndarray[Any, Any]:
    dates = pd.api.types.is_datetime64_any_dtype(start)
    _require(dates == pd.api.types.is_datetime64_any_dtype(end))
    delta = end - start
    return np.asarray(delta.dt.days if dates else delta, dtype=np.int64)


def _shape(values: np.ndarray[Any, Any], age: np.ndarray[Any, Any]) -> tuple[Check, ...]:
    # Compare only equally observable prefixes, including partially mature cohorts.
    for h in np.unique(age)[::-1]:
        ids = np.flatnonzero(age >= h)
        if h < 2 or len(ids) < 2:
            continue
        early, late = np.array_split(ids, 2)
        a, b = (values[i, :h].sum(axis=0) for i in (early, late))
        na, nb = np.abs(a).sum(), np.abs(b).sum()
        if min(na, nb) > 0:
            distance = float(np.max(np.abs(np.cumsum(a / na - b / nb))))
            if distance > 0.1:
                return (Check("maturity.shift", "warn", statistic=distance, threshold=0.1),)
    return ()


def _ready_days(
    share: np.ndarray[Any, Any],
    risk: np.ndarray[Any, Any],
    lag: np.ndarray[Any, Any],
    values: np.ndarray[Any, Any],
) -> int | None:
    # Near the boundary compare exact ratios of cell totals. A tolerance alone
    # would also accept cohorts whose true share is just below 19/20.
    # Both event aggregation and lag accumulation contribute rounding error.
    bound = (len(values) + len(risk)) * np.finfo(float).eps
    if np.any(np.abs(share - 0.95) <= bound):
        # Preserve decimal amounts before binary summation can change the crossing.
        sums = [Fraction(0)] * len(risk)
        for k, value in zip(lag, values, strict=True):
            sums[k] += Fraction(str(float(value)))
        cumulative = list(accumulate(y / int(n) for y, n in zip(sums, risk, strict=True)))
        total = cumulative[-1]
        if not total:
            return None
        return next(i for i, value in enumerate(cumulative, 1) if value / total >= Fraction(19, 20))
    hit = np.flatnonzero(share >= 0.95)
    return int(hit[0]) + 1 if len(hit) else None


def _estimate(
    cohorts: pd.Index,
    n: np.ndarray[Any, Any],
    age: np.ndarray[Any, Any],
    y: np.ndarray[Any, Any],
    sq: np.ndarray[Any, Any] | None,
    events: tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]] | None = None,
) -> Maturity:
    h = y.shape[1]
    risk = np.cumsum(np.bincount(age, weights=n, minlength=h + 1)[::-1])[::-1][1:]
    sums = y.sum(axis=0)
    rate = sums / risk
    cumulative = np.cumsum(rate)
    total = float(cumulative[-1])
    center = np.cumsum(rate / risk)[age - 1]
    weighted = y @ (1 / risk)
    checks = _shape(y, age)
    if sq is None:
        # Without second moments only independent cohort totals are observed.
        residual = weighted - n * center
        var = float(residual @ residual)
        checks += (Check("maturity.cluster", "warn"),)
    else:
        # Expand the sum of squared exposure influences (one outcome per row).
        var = float(sq.sum(axis=0) @ (1 / risk**2) - 2 * weighted @ center + n @ (center**2))
    se = float(np.sqrt(max(var, 0)))
    share = cumulative / total if total else np.full(h, np.nan)
    if events is None:
        cells = np.nonzero(y)
        events = cells[1], y[cells]
    days = _ready_days(share, risk, *events)
    dates = isinstance(cohorts, pd.DatetimeIndex)
    ready: Any = pd.NaT if dates else np.nan
    if days is not None:
        ready = cohorts + (pd.Timedelta(days=days) if dates else days)
    frame = pd.DataFrame(
        {
            "exposed": n,
            "age": age,
            "raw": y.sum(axis=1) / n,
            "share": share[age - 1],
            "ready_at": ready,
        },
        index=cohorts.rename("cohort"),
    )
    counts = pd.Series(risk.astype(np.int64), index=pd.RangeIndex(h, name="lag"), name="at_risk")
    return Maturity(
        frame, counts, Interval(total, total - 1.96 * se, total + 1.96 * se), se, checks
    )


def _arms(
    data: pd.DataFrame,
    columns: list[str],
    variant: str | None,
    horizon: int,
    compute: Callable[[pd.DataFrame], Maturity],
) -> Maturity:
    _require(isinstance(horizon, Integral) and not isinstance(horizon, bool) and horizon > 0)
    _require(isinstance(data, pd.DataFrame) and not data.empty and data.columns.is_unique)
    _require(all(c in data for c in columns))
    if variant is None:
        return compute(data.reset_index(drop=True))
    _require(variant in data and data[variant].notna().all())
    groups = list(data.groupby(variant, observed=True, sort=True))
    _require(len(groups) == 2)
    keys = [g for g, _ in groups]
    a, b = (compute(frame.reset_index(drop=True)) for _, frame in groups)
    delta = b.matured.value - a.matured.value
    se = float(np.hypot(a.se, b.se))
    return Maturity(
        pd.concat([a.table, b.table], keys=keys, names=["variant"]),
        pd.concat([a.at_risk, b.at_risk], keys=keys, names=["variant"]),
        Interval(delta, delta - 1.96 * se, delta + 1.96 * se),
        se,
        a.checks + b.checks,
    )


@method(
    id="longterm.maturity",
    needs=pd.DataFrame,
    kind="diagnostic",
    tier="validated",
    coverage=("test_maturity.py::test_immature_cohorts",),
    estimands=("mean", "ATE"),
    designs=("random",),
    assumptions=("maturity.stable",),
    references=("doi:10.1145/2623330.2623634",),
)
def maturity(
    data: pd.DataFrame,
    *,
    exposed_at: str,
    converted_at: str,
    as_of: Any,
    horizon: int,
    value: str | None = None,
    variant: str | None = None,
) -> Maturity:
    """Sum lag-specific means over closed days 0 through H-1.

    Use one row per independent exposure, including missing conversions.
    Dates are local calendar days or integer day numbers. The cutoff is
    exclusive. Optional signed values are amounts at the recorded lag.
    Assume stable lag means across cohorts within each randomized arm.

    Examples
    --------
    >>> import pandas as pd
    >>> d = pd.DataFrame({"c":[0,1], "t":[1,None]})
    >>> maturity(d, exposed_at="c", converted_at="t", as_of=2, horizon=2).matured.value
    1.0
    """

    def compute(frame: pd.DataFrame) -> Maturity:
        start = _days(frame[exposed_at])
        cutoff = _days(pd.Series([as_of]))
        age = _diff(pd.Series(cutoff.iloc[0], index=start.index), start)
        _require((age > 0).all())
        if age.max() < horizon:
            raise NotIdentified(tr("maturity.short"))
        codes, labels = pd.factorize(start, sort=True)
        n = np.bincount(codes)
        seen = frame[converted_at].notna()
        lag = np.zeros(len(start), dtype=int)
        if seen.any():
            lag[seen] = _diff(_days(frame.loc[seen, converted_at]), start[seen])
        _require((lag >= 0).all())
        keep = seen.to_numpy() & (lag < age) & (lag < horizon)
        v = np.ones(keep.sum()) if value is None else _numbers(frame.loc[keep, value])
        pos = codes[keep] * horizon + lag[keep]
        y, sq = (
            np.bincount(pos, weights=w, minlength=len(n) * horizon).reshape(len(n), horizon)
            for w in (v, v * v)
        )
        ages = np.minimum(
            _diff(pd.Series(cutoff.iloc[0], index=range(len(n))), pd.Series(labels)), horizon
        )
        return _estimate(pd.Index(labels), n, ages, y, sq, (lag[keep], v))

    return _arms(
        data,
        [exposed_at, converted_at] + ([] if value is None else [value]),
        variant,
        horizon,
        compute,
    )


def maturity_from_table(
    table: pd.DataFrame,
    *,
    cohort: str,
    lag: str,
    exposed: str,
    value: str,
    horizon: int,
    variant: str | None = None,
) -> Maturity:
    """Sum cell totals divided by exposures old enough for each lag.

    Supply every observed lag starting at zero (including zero events),
    repeating the cohort size. Assume stable delays and independent cohorts.
    Include a sum_sq column of squared exposure values for row-level SEs.
    Without it, integer counts compatible with one conversion per exposure
    are interpreted as binary. Other totals use cohort-cluster inference.

    Examples
    --------
    >>> import pandas as pd
    >>> d = pd.DataFrame({"c":[0], "k":[0], "n":[4], "y":[2]})
    >>> maturity_from_table(d, cohort="c", lag="k", exposed="n", value="y", horizon=1).matured.value
    0.5
    """

    def compute(frame: pd.DataFrame) -> Maturity:
        c = _days(frame[cohort])
        k = _numbers(frame[lag])
        sizes = _numbers(frame[exposed])
        _require(((k >= 0) & (k == np.floor(k))).all())
        _require(((sizes > 0) & (sizes == np.floor(sizes))).all())
        codes, labels = pd.factorize(c, sort=True)
        order = np.lexsort((k, codes))
        lengths = np.bincount(codes)
        starts = lengths.cumsum() - lengths
        n = sizes[order[starts]].astype(int)
        _require((sizes == n[codes]).all())
        _require((k[order] == np.arange(len(k)) - np.repeat(starts, lengths)).all())
        if np.max(lengths) < horizon:
            raise NotIdentified(tr("maturity.short"))
        ages = np.minimum(lengths, horizon)
        offset = _diff(pd.Series(labels), pd.Series(labels[0], index=range(len(n))))
        cutoff = (offset + ages).max()
        _require((ages == np.minimum(horizon, cutoff - offset)).all())
        keep = k < horizon

        def matrix(col: str) -> np.ndarray[Any, Any]:
            out = np.zeros((len(n), horizon))
            out[codes[keep], k[keep].astype(int)] = _numbers(frame.loc[keep, col])
            return out

        y = matrix(value)
        sq = None
        if "sum_sq" in frame:
            sq = matrix("sum_sq")
            _require((sq >= 0).all() and (y * y <= sq * n[:, None] + 1e-12).all())
        elif (y >= 0).all() and (y == np.floor(y)).all() and (y.sum(axis=1) <= n).all():
            result = _estimate(pd.Index(labels), n, ages, y, y)
            return replace(result, checks=result.checks + (Check("maturity.binary", "warn"),))
        return _estimate(pd.Index(labels), n, ages, y, sq)

    return _arms(table, [cohort, lag, exposed, value], variant, horizon, compute)
