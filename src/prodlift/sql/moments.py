"""Experiment query generation."""

from collections.abc import Sequence

from ..core.errors import DataProblem
from ..core.i18n import tr
from .dialects import resolve, unique


def moments(
    source: str,
    *,
    unit: str,
    variant: str,
    metrics: str | Sequence[str],
    strata: str | Sequence[str] | None = None,
    where: str | None = None,
    dialect: str = "clickhouse",
) -> str:
    """Return SQL for Aggregates.from_table with population covariance (divisor n).

    Each unit must have one variant and stratum. Supply finite, non-null
    additive metric columns and include zero-event units in the source.
    Pass only trusted SQL in where. It is inserted verbatim before summing.

    Examples
    --------
    >>> "covarPopStable" in moments("db.events", unit="u", variant="v", metrics=["y"])
    True
    """
    d = resolve(dialect)
    keys = [variant]
    if strata is not None:
        keys.extend([strata] if isinstance(strata, str) else strata)
    values = [metrics] if isinstance(metrics, str) else list(metrics)
    if not values:
        raise DataProblem(tr("sql.columns"))
    inner = d.sums(source, [*keys, unit], values, where)
    group = ", ".join(map(d.ident, keys))
    # Qualify inputs so ClickHouse cannot substitute output aliases inside aggregates.
    prefix = "units." if dialect == "clickhouse" else ""
    columns = {x: prefix + d.ident(x) for x in values}
    fields = {"n": "COUNT(*)"}
    pairs = [(x, y) for i, x in enumerate(values) for y in values[i:]]
    unique([*keys, "n", *[f"mean_{x}" for x in values], *[f"cov_{x}_{y}" for x, y in pairs]])
    for x in values:
        fields[f"mean_{x}"] = f"AVG({columns[x]})"
    for x, y in pairs:
        fields[f"cov_{x}_{y}"] = f"{d.covariance}({columns[x]}, {columns[y]})"
    output = ", ".join(f"{expr} AS {d.ident(alias)}" for alias, expr in fields.items())
    return f"SELECT {group}, {output}\nFROM (\n{inner}\n) AS units\nGROUP BY {group}"
