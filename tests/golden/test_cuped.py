import pytest

import prodlift as lift
from prodlift import experiment


def test_cuped(dataset, golden):
    t = lift.Trial(dataset("nsw_mixtape"), "treat", 0, (lift.Mean("m", "re78", ("re75",)),))
    e = experiment.cuped(t, metric="m")
    ref = golden("experiments.cuped")
    print(e.absolute, e.se, e.p_value)
    for key, value in zip(
        (
            "control",
            "treatment",
            "effect_size",
            "effect_size_ci_lower",
            "effect_size_ci_upper",
            "statistic",
            "pvalue",
            "rel_effect_size",
        ),
        (
            e.counterfactual,
            e.observed,
            *e.absolute,
            e.absolute.value / e.se,
            e.p_value,
            e.relative.value,
        ),
        strict=True,
    ):
        assert value == pytest.approx(ref[key], rel=1e-6, abs=0)
