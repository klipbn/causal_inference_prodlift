import pandas as pd

from prodlift import Aggregates


def test_population_moments():
    frame = pd.DataFrame({"v": [1, 1, 1], "x": [1, 3, 5], "y": [2, 5, 2]})
    a = Aggregates.from_frame(frame, "v", ["x", "y"])
    assert a.table.to_dict("records") == [
        {"v": 1, "n": 3, "mean_x": 3, "mean_y": 3, "cov_x_x": 8 / 3, "cov_x_y": 0, "cov_y_y": 2}
    ]
