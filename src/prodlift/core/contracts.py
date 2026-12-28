"""Validated data for causal analyses."""

from collections.abc import Hashable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from ._panel import PanelArrays, dense, exposure, scale
from ._tables import Table, boundary, invalid
from .errors import NotIdentified
from .i18n import tr


@dataclass(frozen=True)
class Panel(Table):
    """Long panel with one observation per unit and period.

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
    maturity: Any = None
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
        self._store(df, [])
        missing = df[self.unit].nunique() * df[self.time].nunique() - len(df)
        if missing:
            self._warn("data.holes", missing)

    def _record_exposure(self, df: pd.DataFrame, bad: NDArray[np.bool_]) -> None:
        # Missing outcomes must not move a launch or conceal a reversal.
        if self.cluster and df.groupby(self.unit, observed=True)[self.cluster].nunique().max() > 1:
            raise invalid(self.cluster)
        d, g = exposure(self, df)
        if g is not None:
            object.__setattr__(self, "_first_launch", g.min())
        elif d.any():
            object.__setattr__(self, "_first_launch", scale(df[self.time])[d == 1].min().item())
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

    def arrays(self) -> PanelArrays:
        """Return ratios weighted by denominator when supplied."""
        return dense(self)

    def window(self, start: Hashable, end: Hashable) -> "Panel":
        """Select an inclusive time interval."""
        df = self.data
        axis = df[self.time]
        result = replace(
            self, data=df.loc[axis.between(boundary(axis, start), boundary(axis, end))]
        )
        object.__setattr__(result, "_first_launch", self._first_launch)
        if self.treated is not None:
            # A left-truncated treatment path cannot identify its original onset.
            object.__setattr__(result, "_onsets", self._onsets)
        return result

    def history(self) -> "Panel":
        """Keep only periods strictly before the first launch."""
        if self._first_launch == np.inf:
            return self
        mask = scale(self.data[self.time]) < self._first_launch
        if not mask.any():
            raise NotIdentified(tr("data.before"))
        return replace(self, data=self.data.loc[mask])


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
    cutoff: float = 0.0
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
