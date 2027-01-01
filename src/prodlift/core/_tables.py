"""Shared normalization for immutable contract descriptions."""

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field
from decimal import Decimal
from hashlib import sha256
from typing import Any, Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from .checks import Check
from .errors import DataProblem
from .i18n import tr


def canonical_label(value: Hashable) -> Hashable:
    """Represent equal numeric labels independently of the first row seen."""
    if isinstance(value, (np.integer, np.floating, np.complexfloating, np.bool_, np.str_)):
        value = value.item()
    if isinstance(value, (float, np.floating)) and value == 0:
        return 0.0
    if isinstance(value, complex):
        return complex(value.real or 0.0, value.imag or 0.0)
    if isinstance(value, Decimal) and value.is_finite():
        if not value:
            return Decimal(0)
        # Decimal.normalize() rounds to the active context precision.
        sign, digits, exponent = value.as_tuple()
        assert isinstance(exponent, int)
        end = len(digits)
        while digits[end - 1] == 0:
            end -= 1
        return Decimal((sign, digits[:end], exponent + len(digits) - end))
    return value


def invalid(field: object) -> DataProblem:
    return DataProblem(tr("data.invalid", field=field))


def pandas_frame(source: Any) -> pd.DataFrame:
    if isinstance(source, pd.DataFrame):
        return source.copy()
    if hasattr(source, "to_pandas"):
        try:
            return source.to_pandas()
        except ModuleNotFoundError:
            if hasattr(source, "to_dict"):
                return pd.DataFrame(source.to_dict(as_series=False))
            raise
    if hasattr(source, "df"):
        return source.df()
    raise invalid("data")


@dataclass(frozen=True)
class Table:
    data: pd.DataFrame
    on_bad_rows: Literal["raise", "drop"] = field(default="raise", kw_only=True)
    _issues: tuple[Check, ...] = field(default=(), init=False, repr=False)

    def issues(self) -> tuple[Check, ...]:
        """Return validation diagnostics."""
        return self._issues

    def _warn(self, key: str, count: int) -> None:
        object.__setattr__(
            self,
            "_issues",
            (*self._issues, Check(key, "warn", statistic=count, params={"count": count})),
        )

    def fingerprint(self) -> str:
        """Hash canonical rows independently of input order and index."""
        return fingerprint_frame(self.data)

    def _prepare(
        self,
        keys: Iterable[str | None],
        metrics: Iterable[str],
        denoms: Iterable[str | None] = (),
        numeric: Iterable[str | None] = (),
        weight: str | None = None,
        assignment: str | None = None,
        fixed: Iterable[str] = (),
        time: str | None = None,
        unique: list[str] | None = None,
        before_drop: Callable[[pd.DataFrame, NDArray[np.bool_]], None] | None = None,
    ) -> pd.DataFrame:
        df = pandas_frame(self.data)
        if not df.columns.is_unique or df.empty or self.on_bad_rows not in ("raise", "drop"):
            raise invalid("data")
        for key in keys:
            if key is not None and (key not in df or df[key].isna().any()):
                raise invalid(key)
        if time is not None:
            df[time] = time_axis(df[time])
            if df[time].isna().any():
                raise invalid(time)
        if unique:
            check_unique(df, unique)
            if before_drop is not None:
                df = df.sort_values(unique)
        if assignment:
            if len({type(canonical_label(x)) for x in df[assignment]}) > 1:
                raise DataProblem(tr("data.key_types", field=assignment))
            groups = df.groupby(assignment, observed=True)
            for key in fixed:
                if groups[key].nunique().max() > 1:
                    raise invalid(key)
        positive = {v for v in denoms if v is not None}
        required = set(metrics) | positive
        bad = np.zeros(len(df), dtype=bool)
        for col in required.union(numeric, [weight]) - {None}:
            if col not in df:
                raise invalid(col)
            try:
                df[col] = df[col].astype("float64")
            except (ValueError, TypeError, OverflowError) as exc:
                raise invalid(col) from exc
            x = df[col].to_numpy()
            if col in required:
                bad |= ~np.isfinite(x)
            if col in positive:
                bad |= x <= 0
            if col == weight and (np.any(x <= 0) or not np.isfinite(x).all()):
                raise invalid(col)
        if bad.any() and (self.on_bad_rows != "drop" or bad.all()):
            raise DataProblem(tr("data.bad", count=int(bad.sum()), field=sorted(required)))
        if before_drop is not None:
            before_drop(df, bad)
        if bad.any():
            self._warn("data.drop", int(bad.sum()))
            df = df.loc[~bad].copy()
        return df

    def _store(self, df: pd.DataFrame, keys: list[str]) -> None:
        if keys:
            df = df.sort_values(keys)
        object.__setattr__(self, "data", df.reset_index(drop=True))


def check_unique(df: pd.DataFrame, keys: list[str]) -> None:
    dup = df.duplicated(keys)
    if dup.any():
        raise DataProblem(
            tr(
                "data.duplicate",
                count=int(dup.sum()),
                sample=df.loc[dup, keys].head(3).to_dict("records"),
            )
        )


def time_axis(values: pd.Series, reference: pd.Series | None = None) -> pd.Series:
    """Parse a homogeneous numeric, ISO date or Period axis without sorting labels."""
    types = pd.api.types
    try:
        if isinstance(values.dtype, pd.CategoricalDtype):
            values = values.astype(object)
        if not (
            types.is_numeric_dtype(values)
            or types.is_datetime64_any_dtype(values)
            or isinstance(values.dtype, pd.PeriodDtype)
        ):
            kind = types.infer_dtype(values, skipna=True)
            if (
                kind in ("date", "datetime", "datetime64")
                or kind == "string"
                and values.str.match(r"^\d{4}-\d{2}-\d{2}").all()
            ):
                values = pd.to_datetime(values)
            elif kind in ("string", "integer", "floating", "mixed-integer-float", "decimal"):
                values = pd.to_numeric(values, dtype_backend="numpy_nullable")
            else:
                raise invalid(values.name)
        if types.is_datetime64_any_dtype(values):
            values = values.dt.as_unit("ns")
            compatible = reference is None or values.dtype == reference.dtype
        elif isinstance(values.dtype, pd.PeriodDtype):
            compatible = reference is None or values.dtype == reference.dtype
        elif types.is_integer_dtype(values) or types.is_float_dtype(values):
            compatible = reference is None or types.is_numeric_dtype(reference)
            if not np.isfinite(values).all():
                raise invalid(values.name)
        else:
            raise invalid(values.name)
        if not compatible:
            raise invalid(values.name)
        return values
    except (TypeError, ValueError, OverflowError) as exc:
        raise invalid(values.name) from exc


def boundary(axis: pd.Series, value: Any) -> Any:
    parsed = time_axis(pd.Series([value], name=axis.name), axis)
    if parsed.isna().any():
        raise invalid(axis.name)
    return parsed.iloc[0]


def fingerprint_frame(data: pd.DataFrame) -> str:
    df = data.sort_index(axis=1)
    digest = sha256(repr(tuple(df.columns)).encode())
    rows = pd.util.hash_pandas_object(df, index=False).to_numpy()
    digest.update(np.sort(rows).tobytes())
    return digest.hexdigest()
