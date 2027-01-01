import pytest

from prodlift.stats.sequential import confidence_sequence


def test_half_width(golden):
    for n, width in golden("formulas.confidence_sequence_half_width").items():
        bounds = confidence_sequence(0, 1, int(n), alpha=0.05, planned_n=1000)
        print(n, bounds)
        assert bounds == pytest.approx((-width, width), abs=1e-9, rel=0)
