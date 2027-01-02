import numpy as np
import pandas as pd
import pytest

from prodlift import CrossSection, rerun
from prodlift.interference import exposure, two_stage
from tests.compare import same


def contact(z: int, neighbors: tuple[int, ...]) -> int:
    return z if all(x == z for x in neighbors) else -1


def test_network_numbers() -> None:
    cs = CrossSection(pd.DataFrame({"y": [1, 3, 5, 7, 20, 30], "z": [0, 0, 1, 1, 0, 1]}), "y", "z")
    graph = [[1], [0], [3], [2], [5], [4]]
    e = exposure(cs, graph, contact, 0.5)
    expected = 4
    print(e.absolute.value, expected)
    assert e.absolute.value == expected
    assert same(rerun(e, cs).absolute, e.absolute)
    # Isolated first unit has twice the probability of complete control.
    graph[0] = []
    assert exposure(cs, graph, contact, 0.5).absolute.value == pytest.approx(6 - 7 / 3)


def test_cluster_numbers() -> None:
    g = np.repeat(np.arange(6), 4)
    s = np.where(g < 3, 0, 0.5)
    z = (g >= 3) * (np.arange(len(g)) % 2)
    cs = CrossSection(
        pd.DataFrame({"y": g % 3 + 2 * s + 3 * z, "z": z, "g": g, "s": s}), "y", "z", cluster="g"
    )
    table = two_stage(cs, "s")
    expected = [3, 1, 4, 2.5]
    print([e.absolute.value for e in table], expected)
    assert [e.absolute.value for e in table] == expected
    assert same(rerun(table[2], cs).absolute, table[2].absolute)

    assert table[1].se == pytest.approx(np.sqrt(2 / 3))


def test_simulated_probabilities() -> None:
    cs = CrossSection(pd.DataFrame({"y": [1, 3, 5, 7, 20, 30], "z": [0, 0, 1, 1, 0, 1]}), "y", "z")
    graph = [[], [0], [3], [2], [5], [4]]
    mapping = {(0,): 0, (1,): 1, (0, 0): 0, (1, 1): 1, (0, 1): -1, (1, 0): -1}
    e = exposure(cs, graph, mapping, 0.25, draws=20000, seed=9)
    # Relative control weights are 0.75 and 1.
    expected = 6 - 3.75 / 1.75
    print(e.absolute.value, expected)
    assert e.absolute.value == pytest.approx(expected, abs=0.02)
    assert same(rerun(type(e).from_json(e.to_json()), cs), e)
