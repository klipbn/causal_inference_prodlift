from dataclasses import replace

import pytest

import prodlift as lift

effect = lift.Effect(
    "experiment.mean",
    "sales",
    "total",
    lift.Interval(80, 60, 100),
    se=10,
    meta={"period": "May", "geo": "US"},
)


def test_exports() -> None:
    mmm = lift.bridge.mmm
    table = mmm.lift_tests([effect, effect], ["tv", "radio"], 0, [40, 20])
    assert list(table) == ["channel", "x", "delta_x", "delta_y", "sigma"]
    assert table.values.tolist() == [["tv", 0, 40, 80, 10], ["radio", 0, 20, 80, 10]]
    assert table.attrs["experiments"] == (effect.meta, effect.meta)
    assert table.attrs["checks"] == ()
    prior = mmm.roi_prior(effect, 40, mmm_geo="US", mmm_period="May")
    assert isinstance(prior, tuple) and prior.attrs["experiments"] == (effect.meta,)
    assert prior.attrs["checks"] == ()


@pytest.mark.parametrize("field", ["mmm_geo", "mmm_period"])
def test_window(field: str) -> None:
    mmm = lift.bridge.mmm
    with pytest.warns(UserWarning) as warnings:
        prior = mmm.roi_prior(effect, 40, **{field: "other"})
    assert len(warnings) == 1
    with pytest.warns(UserWarning):
        table = mmm.lift_tests([effect], "tv", 0, 40, **{field: "other"})
    for result in (prior, table):
        (check,) = result.attrs["checks"]
        assert check.status == "warn" and check.text("ru") != check.text("en")


@pytest.mark.parametrize("value", [-2, 0, float("nan")])
def test_invalid(value: float) -> None:
    mmm = lift.bridge.mmm
    for bad in (
        replace(effect, absolute=lift.Interval(value, -3, 3)),
        replace(effect, se=value),
        replace(effect, se=None),
    ):
        with pytest.raises(lift.DataProblem):
            mmm.roi_prior(bad, 40)
        with pytest.raises(lift.DataProblem):
            mmm.lift_tests([bad], "tv", 0, 40)
    with pytest.raises(lift.DataProblem):
        mmm.roi_prior(effect, value)
    with pytest.raises(lift.DataProblem):
        mmm.lift_tests([effect], "tv", 0, value)
    with pytest.raises(lift.DataProblem):
        mmm.lift_tests([effect], ["tv", "radio"], 0, 40)
