"""A partially exposed launch period stays outside every estimate."""

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest

import prodlift as lift
from tests.compare import same

Fit = Callable[[lift.Panel], lift.Effect]
COMMON: dict[str, dict[str, Any]] = {
    "did.continuous": {"dose": "dose"},
    "geo.lift": {"spend": 10.0, "params": {"inference": "bootstrap", "draws": 20}},
    "synth.sdid": {"inference": "bootstrap", "draws": 20},
    "geo.tbr": {},
}
STAGGERED: dict[str, dict[str, Any]] = {
    "did.att_gt": {},
    "did.imputation": {},
    "did.twfe": {},
    "did.etwfe": {},
    "did.interaction_weighted": {},
    "did.stacked": {"pre": 2, "post": 2},
    "did.lp": {"pre": 2, "post": 2},
    "did.switchers": {},
    "synth.staggered": {"pooling": 0.5},
}
ONE: dict[str, dict[str, Any]] = {
    "synth.sc": {},
    "synth.augmented": {"ridge": 1.0},
    "synth.factor": {"factors": 1},
    "synth.forward": {},
    "synth.matrix_completion": {},
    "synth.penalized": {"penalty": 0.1},
    "synth.robust": {"rank": 1},
    "synth.trop": {},
}


def frame(starts: tuple[int, ...], units: int = 18, periods: int = 10) -> pd.DataFrame:
    """Return a full effect of ten after a launch period worth three."""
    i, t = np.indices((units, periods)).reshape(2, -1)
    rng = np.random.default_rng(5)
    g = np.asarray(starts)[i % len(starts)] if len(starts) > 2 else np.where(i == 1, starts[1], 0)
    if len(starts) == 2 and starts[0] == 0:
        g = np.asarray(starts)[i % 2]
    full, launch = (g > 0) & (t > g), (g > 0) & (t == g)
    y = 20 + rng.normal(size=units)[i] + 0.3 * t + rng.normal(size=len(i)) / 2
    return pd.DataFrame(
        {
            "i": i,
            "t": t,
            "g": g,
            "y": y + 10 * full + 3 * launch,
            "dose": np.where(g > 0, 1.0 + i % 3, 0.0),
            "launch": launch,
        }
    )


def panel(d: pd.DataFrame, **changes: Any) -> lift.Panel:
    return lift.Panel(
        d, "i", "t", "y", cohort="g", **{"cohort_meaning": "includes_launch"} | changes
    )


CASES = [
    *((name, options, (0, 5)) for name, options in COMMON.items()),
    *((name, options, (0, 4, 6)) for name, options in STAGGERED.items()),
    *((name, options, (1, 5)) for name, options in ONE.items()),
]


@pytest.mark.parametrize(("name", "options", "starts"), CASES, ids=[c[0] for c in CASES])
def test_launch_outcomes_never_move_an_estimate(
    name: str, options: dict[str, Any], starts: tuple[int, ...]
) -> None:
    family, function = name.split(".")
    fit: Fit = getattr(getattr(lift, family), function)
    d = frame(starts)
    shock = np.random.default_rng(7).normal(50, 20, len(d)) * d.launch
    before = fit(panel(d), **options)
    after = fit(panel(d.assign(y=d.y + shock)), **options)
    np.testing.assert_allclose(after.absolute, before.absolute, rtol=1e-8, atol=1e-8)
    for field in ("se", "p_value", "counterfactual", "observed"):
        a, b = getattr(before, field), getattr(after, field)
        assert (a is None) == (b is None)
        if a is not None:
            assert b == pytest.approx(a, rel=1e-8, abs=1e-8), field
    assert before.absolute.value == pytest.approx(10, abs=2)


PATHS = {
    "etwfe": {},
    "interaction_weighted": {},
    "stacked": {"pre": 2, "post": 2},
    "lp": {"pre": 2, "post": 2},
    "switchers": {"horizon": 2},
    "twfe": {"event": True},
}


@pytest.mark.parametrize("name", PATHS)
def test_launch_coefficient_is_reported_separately(name: str) -> None:
    fit = getattr(lift.did, name)
    d = frame((0, 4, 6), units=60)
    partial = fit(panel(d), **PATHS[name])
    full = fit(panel(d, cohort_meaning="first_full_period"), **PATHS[name])
    launch, path = partial.tables["launch"], full.tables["event"]
    assert launch.event.tolist() == [0] and 0 not in set(partial.tables["event"].event)
    expected = path[path.event == 0]
    for field in ("att", "se", "low", "high"):
        assert launch[field].item() == pytest.approx(expected[field].item(), rel=1e-9)
    assert launch.att.item() == pytest.approx(3, abs=0.5)
    assert "launch" not in full.tables
    if "event_cov" in partial.tables:
        assert len(partial.tables["event_cov"]) == len(partial.tables["event"])
    assert partial.influence is not None
    assert partial.influence.shape[1] == len(partial.tables["event"])
    assert lift.Effect.from_json(partial.to_json()).tables["launch"].equals(launch)


def test_static_and_dose_launch_tables() -> None:
    d = frame((0, 5), units=60)
    for e in (
        lift.did.twfe(panel(d)),
        lift.did.continuous(panel(d), dose="dose"),
        lift.did.etwfe(panel(d), family="poisson"),
    ):
        assert e.tables["launch"].att.item() == pytest.approx(3, abs=0.5), e.method
        assert e.absolute.value == pytest.approx(10, abs=0.5), e.method


def test_explicit_launch_horizon_is_flagged() -> None:
    d = frame((0, 4, 6))
    e = lift.did.switchers(panel(d), horizon=0)
    assert e.absolute.value == pytest.approx(3, abs=1)
    assert "did.launch" in {c.id for c in e.checks}
    default = lift.did.switchers(panel(d))
    assert default.meta["params"]["horizon"] is None
    assert same(default.absolute, lift.did.switchers(panel(d), horizon=1).absolute)
    assert "did.launch" not in {c.id for c in default.checks}


@pytest.mark.parametrize(
    "name", ["twfe", "etwfe", "interaction_weighted", "continuous", "switchers"]
)
def test_launch_without_a_full_period_is_not_identified(name: str) -> None:
    d = frame((0, 9))
    options = {"dose": "dose"} if name == "continuous" else {}
    with pytest.raises(lift.NotIdentified):
        getattr(lift.did, name)(panel(d), **options)


def test_reversible_switches_skip_the_switch_period() -> None:
    d = frame((0, 4))
    d["on"] = ((d.g > 0) & d.t.between(4, 7)).astype(int)
    p = lift.Panel(d, "i", "t", "y", treated="on", cohort_meaning="includes_launch")
    e = lift.did.switchers(p)
    assert e.absolute.value == pytest.approx(10, abs=1)
    assert e.tables["launch"].att.item() == pytest.approx(3, abs=1)


def test_bacon_warns_about_a_partial_launch(recwarn: pytest.WarningsRecorder) -> None:
    d = frame((0, 4, 6))
    lift.did.bacon(panel(d, cohort_meaning="first_full_period"))
    assert not recwarn.list
    with pytest.warns(UserWarning, match="launch period"):
        lift.did.bacon(panel(d))
