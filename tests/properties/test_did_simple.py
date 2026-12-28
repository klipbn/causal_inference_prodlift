import numpy as np
import pandas as pd
import pytest

import prodlift as lift


def panel(d: pd.DataFrame, cov: bool = False) -> lift.Panel:
    return lift.Panel(d, "i", "t", "y", cohort="g", covariates=("x",) if cov else ())


def test_triple_target() -> None:
    # The group trend gap depends on X and eligibility changes its distribution.
    i = np.arange(40)
    g = i % 2
    a = (i // 2) % 2
    x = (i // 4 < 2 + 6 * a).astype(float)
    change = g * x + 3 * a + 2 * g * a
    d = pd.DataFrame({"i": i, "t": 1, "g": g * 2, "a": a, "x": x, "y": 0.0})
    d = pd.concat([d, d.assign(t=2, y=change)], ignore_index=True)
    for cov in (False, True):
        e = lift.did.triple(panel(d, cov), "a")
        first, second = [
            lift.did.two_by_two(panel(d[d.a == k], cov)).absolute.value for k in (1, 0)
        ]
        assert first - second == pytest.approx(2.6)
        assert e.absolute.value == pytest.approx(2 if cov else first - second)
        assert e.influence is not None
        assert e.se == pytest.approx(np.linalg.norm(e.influence) / len(i))
    with pytest.raises(lift.DataProblem):
        lift.did.triple(panel(d.assign(a=d.t - 1)), "a")
    with pytest.raises(lift.NotIdentified):
        lift.did.triple(panel(d[d.a == 1]), "a")
