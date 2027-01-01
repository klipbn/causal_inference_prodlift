"""Shared identifier rules and unit-level sums."""

import re
from dataclasses import dataclass

from ..core.errors import DataProblem
from ..core.i18n import tr


@dataclass(frozen=True)
class Dialect:
    quote: str
    number: str
    covariance: str
    isolate_filter: bool = False

    def ident(self, name: str) -> str:
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", name):
            raise DataProblem(tr("sql.identifier", name=name))
        return self.quote + name + self.quote

    def sums(self, source: str, keys: list[str], values: list[str], where: str | None) -> str:
        table = ".".join(self.ident(part) for part in source.split("."))
        group = ", ".join(map(self.ident, keys))
        columns = [self.ident(x) for x in values]
        unique(keys + values)
        sums = ", ".join(f"SUM(CAST({x} AS {self.number})) AS {x}" for x in columns)
        clause = "" if where is None else f"\nWHERE {where}"
        if self.isolate_filter and where is not None:
            # ClickHouse resolves SUM(x) AS x in WHERE within the same query block.
            table = f"(SELECT * FROM {table}{clause}\n) AS filtered"
            clause = ""
        return f"SELECT {group}, {sums}\nFROM {table}{clause}\nGROUP BY {group}"


def unique(names: list[str]) -> None:
    if len({x.lower() for x in names}) != len(names):
        raise DataProblem(tr("sql.columns"))


def resolve(name: str) -> Dialect:
    choices = {
        "clickhouse": Dialect("`", "Float64", "covarPopStable", isolate_filter=True),
        "duckdb": Dialect('"', "DOUBLE", "covar_pop"),
        "postgres": Dialect('"', "DOUBLE PRECISION", "covar_pop"),
        "yql": Dialect("`", "Double", "COVAR_POP"),
    }
    if name not in choices:
        raise DataProblem(tr("sql.dialect", name=name))
    return choices[name]
