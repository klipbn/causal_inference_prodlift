import numpy as np
import pandas as pd
import pytest

from prodlift import CrossSection, DataProblem, NotIdentified
from prodlift.interference import exposure, two_stage


def test_no_spillover() -> None:
    z = np.array([0, 0, 1, 1, 0, 1])
    cs = CrossSection(pd.DataFrame({"y": 4 + 2 * z, "z": z}), "y", "z")
    graph = [[i ^ 1] for i in range(len(z))]

    def contact(a: int, b: tuple[int, ...]) -> int:
        return a if a == b[0] else -1

    for draws in (0, 1000):
        assert exposure(cs, graph, contact, 0.5, draws=draws).absolute.value == pytest.approx(2)
    with pytest.raises(NotIdentified):
        exposure(cs, graph, lambda a, b: 0, 0.5)
    with pytest.raises(DataProblem):
        exposure(cs, [[0]] * 6, contact, 0.5)
    with pytest.raises(DataProblem):
        two_stage(cs, "s")
