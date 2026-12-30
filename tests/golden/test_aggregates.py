import pandas as pd

from prodlift import Aggregates


def test_population_moments():
    frame = pd.DataFrame({"v": [1, 1, 1], "x": [1, 3, 5], "y": [2, 5, 2]})
    a = Aggregates.from_frame(frame, "v", ["x", "y"])
    expected = [
        {"v": 1, "n": 3, "mean_x": 3, "mean_y": 3, "cov_x_x": 8 / 3, "cov_x_y": 0, "cov_y_y": 2}
    ]
    print(a.table.to_dict("records"), expected)
    assert a.table.to_dict("records") == expected


def test_table_preserves_fractional_means():
    from functools import reduce
    from operator import add

    parts = []
    for offsets in ([0, 1, 1], [2, 2, 3]) * 25:
        frame = pd.DataFrame({"v": 0, "x": [1e9 + x for x in offsets]})
        table = Aggregates.from_frame(frame, "v", "x").table
        parts.append(Aggregates.from_table(pd.DataFrame(table.to_dict("records")), "v", "x"))
    stats = reduce(add, parts).stats(0)
    expected = 150
    print(stats.n, expected, stats.means[0] - 1e9, stats.cov[0, 0])
    assert stats.n == expected
    assert stats.means[0] == 1e9 + 1.5
    assert abs(stats.cov[0, 0] - 11 / 12) < 1e-9
