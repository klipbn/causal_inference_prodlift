import numpy as np
import pytest

from prodlift.experiment.sequential import _boundaries


@pytest.mark.parametrize("spending", ["obrien_fleming", "pocock"])
def test_five_looks(golden, spending):
    expected = golden("formulas.lan_demets_five_looks")[spending]
    actual = _boundaries(spending, 5, 0.95)
    print(spending, np.max(np.abs(np.subtract(actual, expected))))
    assert actual == pytest.approx(expected, abs=1e-3, rel=0)
