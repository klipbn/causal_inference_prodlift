import numpy as np
import pandas as pd
import pytest

import prodlift as lift
from prodlift.core.effect import Effect, Interval


def test_power_rule() -> None:
    def run(value: float, lead: float) -> lift.Check:
        e = Effect(
            "did.att_gt",
            "y",
            "ATT",
            Interval(value, value - 1, value + 1),
            meta={"base": "universal"},
            tables={
                "event": pd.DataFrame({"event": [-2, 0, 1], "att": [lead, value, value]}),
                "event_cov": pd.DataFrame(np.eye(3)),
            },
        )
        return lift.did.pretrend_power(e, power=0.8)

    weak = run(0.1, 0)
    assert weak.status == "warn"
    assert weak.params["bias"] == pytest.approx(1.5 * weak.params["slope"])
    assert run(-7, 0).status == "pass"
    assert run(7, 3).status == "fail"
    assert weak.text("en") != weak.text("ru")


def test_event_input() -> None:
    panel = lift.sim.panel(n=400, periods=7, start=3, effect=1, seed=42).data
    event = lift.did.att_gt(panel, aggregate="event", base="universal")
    assert lift.did.pretrend_power(event).params["slope"] > 0
    with pytest.raises(lift.DataProblem):
        lift.did.pretrend_power(lift.did.att_gt(panel, aggregate="event"))


def test_bacon_unit_and_period_effects() -> None:
    d = pd.DataFrame(
        {"i": np.repeat([1, 2, 3], 3), "t": [1, 2, 3] * 3, "g": [2] * 3 + [3] * 3 + [0] * 3}
    )
    d["y"] = (d.g.gt(0) & d.t.ge(d.g)) * 2 + d.i**2 - d.t**2
    rows = lift.did.bacon(lift.Panel(d, "i", "t", "y", cohort="g"))
    np.testing.assert_allclose(rows.estimate, 2)
