"""Run with the sql dependency group. Only ClickHouse and DuckDB are executed
in CI. PostgreSQL and YQL have snapshot tests only. The where argument is
trusted SQL inserted verbatim. Never pass user input to it.
"""

from chdb import session

import prodlift as lift
from prodlift import experiment, sql


def main() -> None:
    """Compute a difference in mean revenue from two summary rows."""
    db = session.Session()
    db.query(
        "CREATE VIEW events AS SELECT intDiv(number, 2) AS uid, uid % 2 AS arm, "
        "number % 17 + arm AS revenue FROM numbers(10000)"
    )
    query = sql.moments("events", unit="uid", variant="arm", metrics=["revenue"])
    table = db.query(query, "DataFrame")
    data = lift.Aggregates.from_table(table, "arm", "revenue")
    trial = lift.Trial(data, "arm", 0, (lift.Mean("sales", "revenue"),))
    print(experiment.mean(trial, metric="sales").absolute)


if __name__ == "__main__":
    main()
