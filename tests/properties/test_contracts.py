import duckdb
import numpy as np
import pandas as pd
import polars as pl
import pytest

import prodlift as lift


def test_invariance():
    df = pd.DataFrame({"i": [2, 1, 2, 1], "t": [1, 1, 2, 2], "d": [0, 0, 0, 1], "y": [1, 2, 3, 4]})
    before = df.copy()

    def panel(data):
        return lift.Panel(data, "i", "t", "y", treated="d")

    p = panel(df)
    for other in (df.iloc[::-1], pl.DataFrame(df.to_dict("list")), duckdb.from_df(df)):
        q = panel(other)
        assert p.fingerprint() == q.fingerprint()
        for key, val in vars(p.arrays()).items():
            np.testing.assert_equal(val, getattr(q.arrays(), key))
    pd.testing.assert_frame_equal(df, before)
    assert p.fingerprint() != panel(df.assign(y=0)).fingerprint()


def test_trial_permutation():
    df = pd.DataFrame({"i": [1, 1, 2], "v": [0, 0, 1], "x": [2, 1, 4], "y": [3, 4, 5]})

    def fingerprint(data):
        return lift.Trial(data, "v", 0, (lift.Mean("m", "y", ("x",)),), unit="i").fingerprint()

    assert fingerprint(df) == fingerprint(df.iloc[::-1])


@pytest.mark.sql
def test_arrow_table():
    import pyarrow as pa

    table = pa.table({"i": [1, 1], "t": [1, 2], "y": [1, 2], "d": [0, 1]})
    p = lift.Panel(table, "i", "t", "y", treated="d")
    np.testing.assert_equal(p.arrays().Y, [[1, 2]])
