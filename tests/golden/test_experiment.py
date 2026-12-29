import pytest

import prodlift as lift
from prodlift import experiment


@pytest.mark.parametrize("method", ["mean", "ratio"])
def test_nsw(dataset, golden, method):
    trial = lift.Trial(
        dataset("nsw_mixtape"),
        "treat",
        0,
        (lift.Mean("mean", "re78"), lift.Ratio("ratio", "re78", "educ")),
    )
    ref = golden("experiments." + method)
    result = getattr(experiment, method)(trial, metric=method)
    for actual, key in zip(
        (
            result.counterfactual,
            result.observed,
            *result.absolute,
            result.p_value,
            result.absolute.value / result.se,
            result.relative.value,
        ),
        (
            "control",
            "treatment",
            "effect_size",
            "effect_size_ci_lower",
            "effect_size_ci_upper",
            "pvalue",
            "statistic",
            "rel_effect_size",
        ),
        strict=True,
    ):
        assert actual == pytest.approx(ref[key], rel=1e-6, abs=0)
    # tea-tasting uses a log ratio, not the inverse Fieller test.
    assert result.relative.low != pytest.approx(ref["rel_effect_size_ci_lower"])
    assert result.relative.high != pytest.approx(ref["rel_effect_size_ci_upper"])
    print(method, result.absolute, result.p_value, result.relative)
