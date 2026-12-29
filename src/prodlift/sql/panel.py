"""Panel query generation."""

from .dialects import resolve


def panel(
    source: str,
    *,
    unit: str,
    time: str,
    outcome: str,
    denominator: str | None = None,
    where: str | None = None,
    dialect: str = "clickhouse",
) -> str:
    """Sum finite additive columns by unit and time, keeping their names.

    Pass only trusted SQL in where. It is inserted verbatim before aggregation.

    Examples
    --------
    >>> panel("events", unit="u", time="day", outcome="sales").endswith("GROUP BY `u`, `day`")
    True
    """
    values = [outcome] if denominator is None else [outcome, denominator]
    return resolve(dialect).sums(source, [unit, time], values, where)
