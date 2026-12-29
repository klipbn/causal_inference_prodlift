import numpy as np
import pandas as pd
import pytest

import prodlift as lift
from prodlift import experiment, sql


@pytest.mark.parametrize("bad", ["a b", "x'", 'x"', "a`", "x); DROP TABLE t;--", "a.b", "a\n"])
def test_names(bad):
    for key in ("unit", "variant", "metrics", "strata"):
        args = {"unit": "u", "variant": "v", "metrics": ["x"]}
        args[key] = bad
        with pytest.raises(lift.DataProblem):
            sql.moments("events", **args)
    with pytest.raises(lift.DataProblem):
        sql.panel("events", unit="u", time="t", outcome="x", denominator=bad)
    with pytest.raises(lift.DataProblem):
        sql.panel("events." + bad.replace(".", " "), unit="u", time="t", outcome="x")


@pytest.mark.parametrize(
    "dialect,q,cov,number",
    [("postgres", '"', "covar_pop", "DOUBLE PRECISION"), ("yql", "`", "COVAR_POP", "Double")],
)
def test_snapshot(dialect, q, cov, number):
    args = {"source": "db.events", "unit": "u", "where": "a = 'b'", "dialect": dialect}
    assert (
        sql.panel(**args, time="t", outcome="x")
        == f"""SELECT "u", "t", SUM(CAST("x" AS {number})) AS "x"
FROM "db"."events"
WHERE a = 'b'
GROUP BY "u", "t" """.strip().replace('"', q)
    )
    assert (
        sql.moments(**args, variant="v", metrics=["x"])
        == f"""SELECT "v", COUNT(*) AS "n", AVG("x") AS "mean_x", {cov}("x", "x") AS "cov_x_x"
FROM (
SELECT "v", "u", SUM(CAST("x" AS {number})) AS "x"
FROM "db"."events"
WHERE a = 'b'
GROUP BY "v", "u"
) AS units
GROUP BY "v" """.strip().replace('"', q)
    )


@pytest.mark.sql
@pytest.mark.parametrize("dialect", ["clickhouse", "duckdb"])
def test_queries(dialect):
    i = np.arange(100)
    u = i // 2
    df = pd.DataFrame(
        {"u": u, "v": u % 2, "s": u // 2 % 2, "t": u % 3, "y": i % 7 + u % 2, "d": i % 5 + 2}
    )
    if dialect == "duckdb":
        import duckdb

        db = duckdb.connect()
        db.register("events", df)

        def run(query):
            return db.sql(query).df()
    else:
        import chdb

        def run(query):
            return chdb.query("WITH events AS (SELECT * FROM Python(df)) " + query, "DataFrame")

    args = {"source": "events", "unit": "u", "where": "u < 48", "dialect": dialect}
    rows = df[df.u < 48]
    panel = run(sql.panel(**args, time="t", outcome="y", denominator="d"))
    expected = rows.groupby(["u", "t"])[["y", "d"]].sum()
    pd.testing.assert_frame_equal(
        panel.set_index(["u", "t"]).sort_index(), expected, check_dtype=False
    )
    query = sql.moments(**args, variant="v", metrics=["y", "d"], strata="s")
    if dialect == "clickhouse":
        assert query.count("covarPopStable") == 3
    table = run(query)
    agg = lift.Aggregates.from_table(table, ["v", "s"], ["y", "d"])
    metrics = (lift.Mean("mean", "y"), lift.Ratio("ratio", "y", "d"))
    trial = lift.Trial(rows, "v", 0, metrics, unit="u", strata="s")
    ref = trial.aggregates()
    for v in range(2):
        for s in range(2):
            a, b = agg.stats(v, s), ref.stats(v, s)
            assert a.n == b.n == 12
            np.testing.assert_allclose(a.means, b.means, atol=1e-9, rtol=0)
            np.testing.assert_allclose(a.cov, b.cov, atol=1e-9, rtol=0)
    for name in ("mean", "ratio"):
        fn = getattr(experiment, name)
        e = fn(trial, metric=name)
        for data in (ref, agg):
            actual = fn(lift.Trial(data, "v", 0, metrics, strata="s"), metric=name)
            assert (*actual.absolute, actual.se, actual.p_value) == pytest.approx(
                (*e.absolute, e.se, e.p_value), abs=1e-9
            )


@pytest.mark.sql
@pytest.mark.slow
def test_ten_million():
    import duckdb

    with duckdb.connect() as db:
        db.execute(
            "CREATE VIEW events AS SELECT i // 2 AS u, (i // 2) % 2 AS v, "
            "i % 10 + v AS y FROM range(10000000) AS t(i)"
        )
        query = sql.moments("events", unit="u", variant="v", metrics="y", dialect="duckdb")
        table = db.sql(query).df()
    assert len(table) == 2
    agg = lift.Aggregates.from_table(table, "v", "y")
    assert agg.stats(0).n == agg.stats(1).n == 2500000
    trial = lift.Trial(agg, "v", 0, (lift.Mean("m", "y"),))
    assert experiment.mean(trial, metric="m").absolute.value == pytest.approx(2, abs=1e-9)


@pytest.mark.sql
@pytest.mark.parametrize("kind", ["panel", "moments"])
def test_clickhouse_metric_filter(kind: str) -> None:
    import chdb

    source = "WITH events AS (SELECT 1 AS u, 1 AS v, arrayJoin([1, 2, 3]) AS y) "
    if kind == "panel":
        query = sql.panel("events", unit="u", time="v", outcome="y", where="y > 1")
        field = "y"
    else:
        query = sql.moments("events", unit="u", variant="v", metrics="y", where="y > 1")
        field = "mean_y"
    result = chdb.query(source + query, "DataFrame")
    assert result[field].tolist() == [5.0]
