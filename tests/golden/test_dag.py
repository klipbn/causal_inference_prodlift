import numpy as np
import pandas as pd
import pytest

from prodlift.dag import Graph


def test_exact_null() -> None:
    # r=1/2, n=6: integrate density 3(1-r²)/4 over both tails.
    x = np.array([1.0, -1, 0, 0, 0, 0])
    y = x + np.sqrt(3) * np.array([0.0, 0, 1, -1, 0, 0])
    data = pd.DataFrame({"X": x, "Y": y, "Z": [0, 0, 0, 0, 1, -1]})
    checks = Graph([], nodes="XYZ").test(data)
    assert len(checks) == 3
    expected = 0.3125
    print(checks[0].params["p"], expected)
    assert checks[0].params["p"] == pytest.approx(expected, abs=1e-12)
    assert checks[0].statistic == pytest.approx(0.9375, abs=1e-12)
