"""Run explicitly in the PyMC-Marketing CI job."""

import pymc as pm
import pymc.dims as pmd
import pytest
from pymc_marketing.mmm.lift_test import add_saturation_observations

from prodlift import Effect, Interval, bridge


def test_pymc_marketing() -> None:
    effect = Effect("experiment.mean", "sales", "total", Interval(8, 6, 10), se=1)
    frame = bridge.mmm.lift_tests([effect, effect], ["tv", "radio"], 0, [10, 20])
    with pm.Model(coords={"channel": ["radio", "tv"]}) as model:
        pmd.HalfNormal("slope", dims="channel")
        add_saturation_observations(frame, {"beta": "slope"}, lambda x, beta: x * beta)
        assert model["lift_measurements"] in model.observed_RVs
        with pytest.raises(ValueError, match="sigma"):
            add_saturation_observations(
                frame.assign(sigma=0), {"beta": "slope"}, lambda x, beta: x * beta
            )
