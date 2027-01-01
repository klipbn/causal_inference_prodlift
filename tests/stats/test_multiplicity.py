import numpy as np
import pytest
from statsmodels.stats.multitest import multipletests

from prodlift.stats.multiplicity import adjust, romano_wolf


@pytest.mark.parametrize(
    ("method", "reference"), [("holm", "holm"), ("bh", "fdr_bh"), ("by", "fdr_by")]
)
def test_adjust(method: str, reference: str) -> None:
    p = np.array([0.2, 0.001, 0, 0.05, 0.2, 1, 0.002])
    np.testing.assert_allclose(adjust(p, method), multipletests(p, method=reference)[1], rtol=1e-14)


def test_stepdown() -> None:
    estimates = np.array([1.0, 4.0, 2.0])
    draws = 999
    samples = abs(np.random.default_rng(4).normal(size=(draws, 3)))
    counts = [
        (samples.max(axis=1) >= 4).sum(),
        (samples[:, [0, 2]].max(axis=1) >= 2).sum(),
        (samples[:, 0] >= 1).sum(),
    ]
    p = romano_wolf(estimates, np.eye(3), draws=draws, rng=np.random.default_rng(4))
    np.testing.assert_allclose(p, (1 + np.maximum.accumulate(counts)[[2, 0, 1]]) / (draws + 1))


def test_invalid_inputs() -> None:
    from prodlift.core.errors import DataProblem

    with pytest.raises(DataProblem):
        adjust([np.nan])
    with pytest.raises(DataProblem):
        adjust([0.1], "unknown")
    with pytest.raises(DataProblem):
        romano_wolf([1], np.zeros((10, 1)), draws=20, rng=np.random.default_rng(0))


@pytest.mark.parametrize("scale", [1e155, 1e-200])
def test_stepdown_extreme_units(scale: float) -> None:
    p = romano_wolf([8 * scale], [[scale], [-scale]], draws=999, rng=np.random.default_rng(1))
    assert p[0] == 0.001
