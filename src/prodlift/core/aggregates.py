"""Population moments for independent, disjoint sets of experimental units."""

import math
from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import chain
from math import fsum
from typing import Self

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from ._tables import canonical_label, invalid, pandas_frame
from .errors import DataProblem
from .i18n import tr

Names = str | Sequence[str]
Array = NDArray[np.float64]
Key = tuple[Hashable, ...]


def _kind(value: Hashable) -> type:
    if isinstance(value, (bool, np.bool_)):
        return bool
    if isinstance(value, (int, np.integer)):
        return int
    if isinstance(value, (float, np.floating)):
        return float
    if isinstance(value, str):
        return str
    return type(value)


def _check_types(name: str, kinds: set[type]) -> None:
    # Text labels may coexist with numbers. Python equates 0, False and 0.0.
    if len(kinds - {str}) > 1:
        raise DataProblem(tr("data.key_types", field=name))


def _names(value: Names) -> tuple[str, ...]:
    names = (value,) if isinstance(value, str) else tuple(value)
    if (
        not names
        or not all(isinstance(k, str) and k for k in names)
        or len(set(names)) != len(names)
    ):
        raise invalid("columns")
    return names


def _fields(columns: tuple[str, ...]) -> list[str]:
    return [
        "n",
        *[f"mean_{x}" for x in columns],
        *[f"cov_{x}_{y}" for i, x in enumerate(columns) for y in columns[i:]],
    ]


def _numeric(df: pd.DataFrame, names: Sequence[str]) -> Array:
    try:
        values = df[list(names)].to_numpy(dtype=float)
    except (ValueError, TypeError, OverflowError) as exc:
        raise invalid(names) from exc
    if not np.isfinite(values).all():
        raise invalid(names)
    return np.asarray(values, dtype=float)


@dataclass(frozen=True)
class Moments:
    """Count, means and population covariance in declared column order."""

    n: int
    _totals: tuple[Fraction, ...]
    cov: Array

    @property
    def means(self) -> Array:
        """Round only once, even after many merges."""
        return np.array([float(x / self.n) for x in self._totals])

    @classmethod
    def _frame(cls, values: Array) -> Self:
        n = len(values)
        # Canonical order stabilizes fingerprints. Preserve the residual even where
        # longdouble has the same precision as double.
        values = values[np.lexsort(values.T)]
        sums = []
        for x in values.T:
            total = fsum(x)
            residual = fsum(chain(x, [-total]))
            sums.append(Fraction(total) + Fraction(residual))
        totals = tuple(sums)
        offsets = values - np.array([float(t / n) for t in totals])
        offsets -= offsets.mean(axis=0)
        return cls(n, totals, offsets.T @ offsets / n)

    def _merge(self, other: "Moments") -> Self:
        n = self.n + other.n
        pairs = list(zip(self._totals, other._totals, strict=True))
        delta = np.array([float(a / self.n - b / other.n) for a, b in pairs])
        p, q = self.n / n, other.n / n
        cov = p * self.cov + q * other.cov + p * q * np.outer(delta, delta)
        return type(self)(n, tuple(a + b for a, b in pairs), cov)


class Aggregates:
    """One record per variant and optional stratum, from disjoint units.

    Chan, Golub & LeVeque (1983), doi:10.1080/00031305.1983.10483115.
    Population covariance combines within-group covariances and the outer
    product of the difference of means weighted by both group shares.

    Examples
    --------
    >>> df = pd.DataFrame(dict(v=[0,0], y=[1.,3.]))
    >>> a = Aggregates.from_frame(df, "v", ["y"])
    >>> (a+a).stats(0).cov.tolist()
    [[1.0]]
    >>> Aggregates.from_table(a.table, "v", ["y"]).stats(0).n
    2
    """

    group_by: tuple[str, ...]
    columns: tuple[str, ...]
    _types: dict[str, set[type]]
    _groups: dict[Key, Moments]

    def __init__(self, table: pd.DataFrame, group_by: Names, columns: Names) -> None:
        self._load(table, group_by, columns, True)

    @classmethod
    def from_frame(cls, df: pd.DataFrame, group_by: Names, columns: Names) -> Self:
        """Summarize finite unit-level observations, one row per unit."""
        obj = cls.__new__(cls)
        obj._load(df, group_by, columns, False)
        return obj

    @classmethod
    def from_table(cls, table: pd.DataFrame, group_by: Names, columns: Names) -> Self:
        """Read keys, n, mean_X and upper triangle cov_X_Y (divisor n).

        Optional sum_error_X fields preserve sum(X) - n * mean_X for
        every metric. Without them the supplied means are treated as exact.
        """
        return cls(table, group_by, columns)

    def _load(self, source: pd.DataFrame, group_by: Names, columns: Names, summary: bool) -> None:
        self.group_by, self.columns = _names(group_by), _names(columns)
        keys = list(self.group_by)
        fields = _fields(self.columns)
        errors = [f"sum_error_{x}" for x in self.columns]
        schema = keys + fields
        df = pandas_frame(source)
        required = schema if summary else keys + list(self.columns)
        if (
            df.empty
            or not df.columns.is_unique
            or not set(required) <= set(df)
            or len(set(schema + errors)) != len(schema + errors)
            or set(keys) & set(self.columns)
            or df[keys].isna().any().any()
        ):
            raise invalid("columns")
        self._types = {k: {_kind(x) for x in df[k]} for k in keys}
        for name, kinds in self._types.items():
            _check_types(name, kinds)
        rows = df[keys].itertuples(index=False, name=None)
        labels = (tuple(map(canonical_label, row)) for row in rows)
        self._groups = {}
        if summary:
            if set(df) == set(schema + errors):
                fields.extend(errors)
                schema.extend(errors)
            if set(df) != set(schema):
                raise invalid(keys)
            values = _numeric(df, fields[1:])
            for key, n, row in zip(labels, df["n"], values, strict=True):
                if key in self._groups:
                    raise invalid(keys)
                self._groups[key] = self._parse(n, row)
        else:
            raw = _numeric(df, self.columns)
            # Pandas may infer a floating index for object-valued integer keys.
            positions: dict[Key, list[int]] = {}
            for index, key in enumerate(labels):
                positions.setdefault(key, []).append(index)
            for key, indices in positions.items():
                self._groups[key] = Moments._frame(raw[indices])
        self._validate()

    def _parse(self, n: int, row: Array) -> Moments:
        if (
            isinstance(n, bool)
            or not isinstance(n, (int, float, np.integer, np.floating))
            or not 1 <= n <= 2**63 - 1
            or int(n) != n
        ):
            raise invalid("n")
        d = len(self.columns)
        i, j = np.triu_indices(d)
        cov = np.empty((d, d))
        end = d + len(i)
        cov[i, j] = cov[j, i] = row[d:end]
        if np.any(cov.diagonal() < 0) or (n == 1 and cov.any()):
            raise invalid("cov")
        eigen = np.linalg.eigvalsh(cov)
        if eigen[0] < -np.finfo(float).eps * d * max(eigen[-1], 0) * 10:
            raise invalid("cov")
        totals = []
        for k, mean in enumerate(row[:d]):
            error = float(row[end + k]) if len(row) > end else 0.0
            total = Fraction(float(mean)) * int(n) + Fraction(error)
            if abs(error) > math.ulp(float(mean)) * (int(n) / 2):
                raise invalid("mean")
            totals.append(total)
        return Moments(int(n), tuple(totals), cov)

    def _validate(self) -> None:
        for m in self._groups.values():
            if m.n > 2**63 - 1 or not np.isfinite(m.cov).all():
                raise invalid("moments")
            m.cov.setflags(write=False)

    @property
    def table(self) -> pd.DataFrame:
        """Export flat SQL-compatible records in canonical key order."""
        triangle = np.triu_indices(len(self.columns))
        rows = []
        errors = []
        for m in self._groups.values():
            means = m.means
            rows.append((m.n, *means, *m.cov[triangle]))
            errors.append(
                [
                    float(total - Fraction(float(mean)) * m.n)
                    for total, mean in zip(m._totals, means, strict=True)
                ]
            )
        df = pd.DataFrame(rows, columns=_fields(self.columns))
        for i, name in enumerate(self.group_by):
            labels = [key[i] for key in self._groups]
            exact = int in self._types[name] and any(
                isinstance(x, (int, np.integer)) and not -(2**63) <= int(x) < 2**63 for x in labels
            )
            df.insert(i, name, pd.Series(labels, dtype=object if exact else None))
        if np.any(errors):
            df[[f"sum_error_{x}" for x in self.columns]] = errors
        keys = list(self.group_by)
        try:
            return df.sort_values(keys, ignore_index=True)
        except TypeError:
            # Mixed labels such as 0 and "B" have no shared ordering.
            return df.sort_values(
                keys,
                key=lambda col: col.map(lambda x: (type(x).__name__, repr(x))),
                ignore_index=True,
            )

    def stats(self, *key: Hashable) -> Moments:
        """Look up one group by its ordered key values."""
        if key not in self._groups:
            raise invalid(key)
        return self._groups[key]

    def by_variant(self, variant: Hashable) -> Moments:
        """Pool all strata of a variant, including between-stratum variation."""
        groups = [m for k, m in self._groups.items() if k[0] == variant]
        if not groups:
            raise invalid(variant)
        pooled = groups[0]
        for group in groups[1:]:
            pooled = pooled._merge(group)
        return pooled

    def __add__(self, other: "Aggregates") -> Self:
        if not isinstance(other, Aggregates) or (self.group_by, self.columns) != (
            other.group_by,
            other.columns,
        ):
            raise invalid("columns")
        obj = type(self).__new__(type(self))
        obj.group_by, obj.columns = self.group_by, self.columns
        obj._types = {k: self._types[k] | other._types[k] for k in self.group_by}
        for name, kinds in obj._types.items():
            _check_types(name, kinds)
        obj._groups = self._groups.copy()
        for key, m in other._groups.items():
            obj._groups[key] = obj._groups[key]._merge(m) if key in obj._groups else m
        obj._validate()
        return obj
