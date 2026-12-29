from functools import reduce
from operator import add

import numpy as np
import pandas as pd

from prodlift import Aggregates


def test_chan_50_parts():
    rng = np.random.default_rng(142)
    x = 1e9 + rng.normal(size=10000)
    df = pd.DataFrame(
        {
            "v": np.arange(len(x)) % 2,
            "s": rng.integers(3, size=len(x)),
            "x": x,
            "y": -2 * x + rng.normal(size=len(x)),
        }
    )

    def moments(frame):
        return Aggregates.from_frame(frame, ["v", "s"], ["x", "y"])

    whole = moments(df)
    parts = [moments(df.iloc[i::50]) for i in range(50)]
    merged = reduce(add, parts)
    restored = [Aggregates.from_table(p.table, p.group_by, p.columns) for p in parts]
    for a in [merged, reduce(add, reversed(parts)), reduce(add, restored)]:
        np.testing.assert_allclose(a.table, whole.table, atol=1e-9, rtol=0)
    for key, g in df.groupby(["v", "s"]):
        z = g[["x", "y"]].to_numpy() - [1e9, -2e9]
        np.testing.assert_allclose(merged.stats(*key).cov, np.cov(z.T, ddof=0), atol=1e-9, rtol=0)
    naive = np.mean(x * x) - x.mean() ** 2
    print(
        "naive",
        naive,
        "variance",
        x.var(),
        "max error",
        abs(merged.table - whole.table).max().max(),
    )
    assert abs(naive - x.var()) > 100 * x.var()
