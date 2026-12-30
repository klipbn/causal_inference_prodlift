"""Validated data for causal analyses."""

from collections.abc import Hashable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from ._delay import Adjustment, Maturity, calibrated_hash, prepare
from ._panel import PanelArrays, dense, exposure, scale
from ._tables import Table, boundary, canonical_label, fingerprint_frame, invalid
from .aggregates import Aggregates
from .errors import DataProblem, NotIdentified
from .i18n import tr


@dataclass(frozen=True)
class _History:
    frame: pd.DataFrame
    periods: pd.Index
    cutoff: Any
    label: Any
    launch: int | float
    onsets: pd.Series | None
    exposure: tuple[str, str, str | None, str | None]


@dataclass(frozen=True)
class Panel(Table):
    """Long panel with one observation per unit and period.

    With a single-arm Maturity aligned by exposure date, exclude periods
    younger than the full horizon. For did.att_gt, maturity_mode="correct"
    keeps raw data and scales arrays using independent cohorts closed before
    the panel began. This assumes a stable common lag distribution.

    Examples
    --------
    >>> df = pd.DataFrame(dict(i=[1,1], t=[1,2], y=[1,3], g=[2,2]))
    >>> Panel(df, "i", "t", "y", cohort="g").arrays().Y.tolist()
    [[1.0, 3.0]]
    """

    unit: str
    time: str
    outcome: str
    cohort: str | None = None
    treated: str | None = None
    denominator: str | None = None
    covariates: tuple[str, ...] = ()
    cluster: str | None = None
    weight: str | None = None
    related: tuple[str, ...] = ()
    cohort_meaning: Literal["first_full_period", "includes_launch"] = "first_full_period"
    maturity: Maturity | None = None
    maturity_mode: Literal["drop", "correct"] = "drop"
    _history: _History | None = field(default=None, kw_only=True, repr=False, compare=False)
    _adjustment: Adjustment | None = field(default=None, init=False, repr=False)
    _launch_label: Any = field(default=None, init=False, repr=False)
    _first_launch: int | float = field(default=np.inf, init=False, repr=False)
    _onsets: pd.Series | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if (self.cohort is None) == (self.treated is None) or self.cohort_meaning not in (
            "first_full_period",
            "includes_launch",
        ):
            raise invalid("cohort / treated")
        df = self._prepare(
            [self.unit, self.time, self.cluster, self.treated],
            [self.outcome, *self.related],
            [self.denominator],
            [*self.covariates, self.treated],
            self.weight,
            time=self.time,
            unique=[self.unit, self.time],
            before_drop=self._record_exposure,
        )
        if self.maturity_mode not in ("drop", "correct"):
            raise invalid("maturity_mode")
        history = self._history
        exposure_key = (self.unit, self.time, self.cohort, self.treated)
        # dataclasses.replace carries history only for the same observation frame.
        if history and history.frame is self.data and history.exposure == exposure_key:
            object.__setattr__(self, "_launch_label", history.label)
            object.__setattr__(self, "_first_launch", history.launch)
            object.__setattr__(self, "_onsets", history.onsets)
            periods, cutoff = history.periods, history.cutoff
        else:
            periods = pd.Index(df[self.time].unique()).sort_values()
            cutoff = periods.min()
        if self.maturity is not None:
            if self.maturity_mode == "correct":
                periods = pd.Index(df[self.time].unique()).sort_values()
            excluded = self._mature(periods, cutoff)
            if len(excluded):
                df = df.loc[~df[self.time].isin(excluded)]
        self._store(df, [])
        object.__setattr__(
            self,
            "_history",
            _History(
                self.data,
                periods,
                cutoff,
                self._launch_label,
                self._first_launch,
                self._onsets,
                exposure_key,
            ),
        )
        missing = df[self.unit].nunique() * df[self.time].nunique() - len(df)
        if missing:
            self._warn("data.holes", missing)

    def _mature(self, times: pd.Index, cutoff: Any) -> pd.Index:
        assert self.maturity is not None
        young, adjustment, check = prepare(
            self.maturity, times, self.maturity_mode == "correct", cutoff
        )
        object.__setattr__(self, "_adjustment", adjustment)
        object.__setattr__(self, "_issues", (*self._issues, check, *self.maturity.checks))
        return times[young] if adjustment is None else times[:0]

    def _record_exposure(self, df: pd.DataFrame, bad: NDArray[np.bool_]) -> None:
        # Missing outcomes must not move a launch or conceal a reversal.
        if self.cluster and df.groupby(self.unit, observed=True)[self.cluster].nunique().max() > 1:
            raise invalid(self.cluster)
        d, g = exposure(self, df)
        if g is not None:
            object.__setattr__(self, "_first_launch", g.min())
        elif d.any():
            object.__setattr__(self, "_first_launch", scale(df[self.time])[d == 1].min().item())
        if d.any():
            label = df.loc[d == 1, self.time].min()
            if self.cohort and g is not None and label != self._first_launch:
                label = boundary(df[self.time], df[self.cohort].iloc[np.argmin(g)])
            object.__setattr__(self, "_launch_label", label)
        if self.treated is not None and g is not None:
            # GroupBy.min can infer float64 from mixed integer timestamps and infinity.
            starts = np.flatnonzero(~df[self.unit].duplicated())
            onsets = pd.Series(
                np.minimum.reduceat(g, starts), index=df[self.unit].iloc[starts], dtype=g.dtype
            )
            object.__setattr__(self, "_onsets", onsets)
        # Identification requires a usable observation before treatment.
        if bad.any():
            df = df.loc[~bad]
            d = d[~bad]
        if d.all() or (d[df[self.time] == df[self.time].min()].sum() == df[self.unit].nunique()):
            raise NotIdentified(tr("data.before"))

    def fingerprint(self) -> str:
        return calibrated_hash(super().fingerprint(), self._adjustment)

    def arrays(self) -> PanelArrays:
        """Return ratios weighted by denominator when supplied."""
        a = dense(self)
        if self._adjustment is not None:
            a.Y[:] *= self._adjustment.factor
        return a

    def window(self, start: Hashable, end: Hashable) -> "Panel":
        """Select an inclusive time interval."""
        df = self.data
        axis = df[self.time]
        left, right = boundary(axis, start), boundary(axis, end)
        frame = df.loc[axis.between(left, right)]
        assert self._history is not None
        periods = self._history.periods
        history = replace(
            self._history, frame=frame, periods=periods[periods.slice_indexer(left, right)]
        )
        return replace(self, data=frame, _history=history)

    def _with_outcome(self, frame: pd.DataFrame, name: str) -> "Panel":
        """Refit another outcome on the same rows and historical calibration."""
        assert self._history is not None
        return replace(
            self, data=frame, outcome=name, related=(), _history=replace(self._history, frame=frame)
        )

    def history(self) -> "Panel":
        """Keep only periods strictly before the first launch."""
        if self._first_launch == np.inf:
            return self
        mask = scale(self.data[self.time]) < self._first_launch
        if not mask.any():
            raise NotIdentified(tr("data.before"))
        axis = self.data.loc[mask, self.time]
        return self.window(axis.min(), axis.max())


@dataclass(frozen=True)
class Series(Table):
    """Single time series with a known intervention date.

    Examples
    --------
    >>> Series(pd.DataFrame({"t":[1,2], "y":[0,1]}), "t", "y", 2).issues()
    ()
    """

    time: str
    outcome: str
    start: Hashable
    controls: tuple[str, ...] = ()
    denominator: str | None = None
    season: int | None = None

    def __post_init__(self) -> None:
        df = self._prepare(
            [self.time],
            [self.outcome, *self.controls],
            [self.denominator],
            time=self.time,
            unique=[self.time],
        )
        self._store(df, [self.time])
        object.__setattr__(self, "start", boundary(df[self.time], self.start))
        if not (df[self.time] < self.start).any():
            raise NotIdentified(tr("data.before"))


class _DefaultCutoff(float):
    """Direct RD fits default to zero. Study requires an explicit design choice."""


@dataclass(frozen=True)
class CrossSection(Table):
    """One row per observation, with optional adjustment variables.

    Examples
    --------
    >>> CrossSection(pd.DataFrame({"y":[1,2]}), "y").issues()
    ()
    """

    outcome: str
    treatment: str | None = None
    covariates: tuple[str, ...] = ()
    instruments: tuple[str, ...] = ()
    running: str | None = None
    cutoff: float = _DefaultCutoff(0)
    mediator: str | None = None
    cluster: str | None = None
    weight: str | None = None

    def __post_init__(self) -> None:
        df = self._prepare(
            [self.cluster, self.treatment, self.running, self.mediator, *self.instruments],
            [self.outcome],
            numeric=[*self.covariates, *self.instruments, self.running, self.mediator],
            weight=self.weight,
        )
        if self.treatment and pd.api.types.is_numeric_dtype(df[self.treatment]):
            df[self.treatment] = df[self.treatment].astype(float)
        self._store(df, [])


Direction = Literal["up", "down"]


@dataclass(frozen=True)
class Mean:
    """Arithmetic mean of unit totals.

    Examples
    --------
    >>> Mean("sales", "amount").better
    'up'
    """

    name: str
    column: str
    covariates: tuple[str, ...] = ()
    better: Direction = "up"


@dataclass(frozen=True)
class Ratio:
    """Ratio of summed numerators to summed denominators.

    Examples
    --------
    >>> Ratio("rate", "success", "count").denominator
    'count'
    """

    name: str
    numerator: str
    denominator: str
    covariates: tuple[str, ...] = ()
    better: Direction = "up"


@dataclass(frozen=True)
class Quantile:
    """Population quantile of unit totals.

    Examples
    --------
    >>> Quantile("median", "amount", 0.5).q
    0.5
    """

    name: str
    column: str
    q: float
    better: Direction = "up"

    def __post_init__(self) -> None:
        if not 0 < self.q < 1:
            raise invalid("q")


@dataclass(frozen=True)
class Trial(Table):
    """Experiment with stable assignments and additive unit-level metrics.

    Examples
    --------
    >>> df = pd.DataFrame({"i":[1,1,2], "v":[0,0,1], "y":[1,2,5]})
    >>> Trial(df, "v", 0, (Mean("sales", "y"),), unit="i").data.y.tolist()
    [3.0, 5.0]
    """

    data: pd.DataFrame | Aggregates
    variant: str
    control: Hashable
    metrics: tuple[Mean | Ratio | Quantile, ...]
    unit: str | None = None
    cluster: str | None = None
    strata: str | None = None
    exposed: str | None = None
    time: str | None = None
    expected_split: Mapping[Hashable, float] | None = None

    def __post_init__(self) -> None:
        if not self.metrics or len({m.name for m in self.metrics}) != len(self.metrics):
            raise invalid("metrics")
        sums = set()
        cov: set[str] = set()
        den = set()
        for m in self.metrics:
            if m.better not in ("up", "down"):
                raise invalid("better")
            if isinstance(m, Ratio):
                sums.update([m.numerator, m.denominator])
                den.add(m.denominator)
            else:
                sums.add(m.column)
            if not isinstance(m, Quantile):
                cov.update(m.covariates)
        if isinstance(self.data, Aggregates):
            self._validate_summary(sums | cov, den)
            return
        fixed = [k for k in (self.variant, self.cluster, self.strata) if k]
        df = self._prepare(
            [self.unit, self.time, self.exposed, *fixed],
            sums,
            den,
            cov,
            assignment=self.unit,
            fixed=fixed,
        )
        if self.unit:
            if self.unit in sums:
                raise invalid(self.unit)
            if df[self.unit].duplicated().any():
                # Canonical ties keep sums and ancillary fields stable across shuffles.
                order = pd.util.hash_pandas_object(df, index=False).to_numpy().argsort()
                df = df.iloc[order]
                if self.time:
                    df = df.sort_values(self.time, kind="stable")
                groups = df.groupby(self.unit, sort=True, observed=True)
                agg = {k: "sum" if k in sums else "first" for k in df if k != self.unit}
                if self.time:
                    agg[self.time] = "min"
                if self.exposed:
                    agg[self.exposed] = "max"
                df = groups.agg(agg).reset_index()
        self._store(df, [self.unit] if self.unit else [])

    def _validate_summary(self, required: set[str], den: set[str]) -> None:
        a = self.data
        keys = (self.variant,) if self.strata is None else (self.variant, self.strata)
        if a.group_by != keys or not required.issubset(a.columns) or self.on_bad_rows != "raise":
            raise invalid("columns")
        for field_name in ("unit", "cluster", "time", "exposed"):
            if getattr(self, field_name) is not None:
                self.rows(field_name)
        for col in den:
            if (a.table[f"mean_{col}"] <= 0).any():
                raise invalid(col)

    def rows(self, method: str = "Trial") -> pd.DataFrame:
        """Return normalized unit rows or explain why the method cannot run."""
        if isinstance(self.data, Aggregates):
            raise DataProblem(tr("data.rows_required", method=method))
        return self.data

    def aggregates(self) -> Aggregates:
        """Return population moments by variant and optional stratum."""
        if isinstance(self.data, Aggregates):
            return self.data
        columns: list[str] = []
        for metric in self.metrics:
            if isinstance(metric, Ratio):
                columns.extend([metric.numerator, metric.denominator])
            else:
                columns.append(metric.column)
            if not isinstance(metric, Quantile):
                columns.extend(metric.covariates)
        keys = [self.variant] + ([self.strata] if self.strata else [])
        # No pre-period activity contributes zero, including for new units.
        covariates = {c for m in self.metrics if not isinstance(m, Quantile) for c in m.covariates}
        frame = self.data.fillna(dict.fromkeys(covariates, 0.0)) if covariates else self.data
        return Aggregates.from_frame(frame, keys, list(dict.fromkeys(columns)))

    def fingerprint(self) -> str:
        """Hash canonical aggregate records or the original normalized rows."""
        df = self.data.table if isinstance(self.data, Aggregates) else self.data.copy(deep=False)

        def tagged(value: Hashable) -> str:
            value = canonical_label(value)
            kind = type(value)
            return repr((kind.__module__, kind.__qualname__, value))

        # A label must have the same encoding regardless of its neighbours.
        for name in dict.fromkeys((self.variant, self.strata, self.unit, self.cluster)):
            if name is not None:
                df[name] = [tagged(value) for value in df[name]]
        return fingerprint_frame(df)
