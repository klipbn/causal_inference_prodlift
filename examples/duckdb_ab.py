"""Time a two-metric analysis of ten million generated events in DuckDB."""

from time import perf_counter

import duckdb

import prodlift as lift


def main() -> None:
    """Keep events inside DuckDB and transfer only two moment records."""
    with duckdb.connect() as db:
        db.execute(
            "CREATE VIEW events AS SELECT i // 2 AS uid, uid % 2 AS arm, "
            "i % 10 + arm AS revenue, 1 AS visits FROM range(10000000) AS t(i)"
        )
        query = lift.sql.moments(
            "events", unit="uid", variant="arm", metrics=["revenue", "visits"], dialect="duckdb"
        )
        start = perf_counter()
        table = db.sql(query).df()
        data = lift.Aggregates.from_table(table, "arm", ["revenue", "visits"])
        metrics = (lift.Mean("sales", "revenue"), lift.Ratio("per_visit", "revenue", "visits"))
        trial = lift.Trial(data, "arm", 0, metrics)
        result = lift.experiment.analyze(trial, primary=["sales"])
        elapsed = perf_counter() - start
    print(f"{len(table)} rows transferred in a {elapsed:.3f} s analysis")
    print(result.summary("en"))


if __name__ == "__main__":
    main()
