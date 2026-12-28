import numpy as np
import pandas as pd
import pytest

import prodlift as lift


@pytest.mark.parametrize("kind", ["simple", "event", "calendar", "group"])
def test_untreated_fit(kind: str) -> None:
    p = lift.sim.panel(n=100, periods=6, start=2, effect=0, rho=0.4, seed=17).data
    d = p.data.copy()
    a = lift.did.imputation(p, aggregate=kind)
    d[p.outcome] += 4 * (d[p.time] >= d[p.cohort]) * (d[p.cohort] > 0)
    b = lift.did.imputation(
        lift.Panel(d, p.unit, p.time, p.outcome, cohort=p.cohort), aggregate=kind
    )
    np.testing.assert_allclose([a.absolute.value + 4, a.se], [b.absolute.value, b.se])
    pd.testing.assert_frame_equal(a.tables["pretrend"], b.tables["pretrend"])


def test_lead_regression_and_singleton() -> None:
    d = pd.DataFrame({"i": np.repeat(np.arange(9), 5), "t": np.tile(np.arange(5), 9)})
    d["g"] = np.repeat([1, 1, 1, 3, 3, 3, 0, 0, 0], 5)
    d["y"] = d.i + 2 * d.t + 7 * ((d.g == 3) & (d.t == 1))
    p = lift.Panel(d, "i", "t", "y", cohort="g")
    e = lift.did.imputation(p, aggregate="event", balance_horizon=1, bands="uniform")
    pre = e.tables["pretrend"].set_index("event")
    assert pre.at[-2, "att"] == pytest.approx(7)
    assert pre.at[-3, "att"] == pytest.approx(0, abs=1e-12)
    assert e.tables["event"].units.tolist() == [6, 6]
    assert e.tables["event_cov"].shape == (2, 2)
