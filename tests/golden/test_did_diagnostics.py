from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

import prodlift as lift


@pytest.mark.parametrize(("label", "shift"), [("first_post_year", 0), ("one_year_earlier", -1)])
def test_bacon(label: str, shift: int, golden: Callable[[str], Any]) -> None:
    d = lift.data.load("castle")
    d["y"] = np.log(d.homicide)
    d["g"] = d.sid.map(d[d.post > 0].groupby("sid").year.min()) + shift
    result = lift.did.bacon(lift.Panel(d, "sid", "year", "y", cohort="g"))
    key = f"did_castle.cohort_{label}"
    ref = golden(key + ".bacon")
    print(result.weight @ result.estimate)
    assert result.type.nunique() == 3
    for name, rows in result.groupby("type"):
        np.testing.assert_allclose(
            [rows.weight.sum(), np.average(rows.estimate, weights=rows.weight)],
            [ref["total_weight_" + name], ref["weighted_avg_" + name]],
            rtol=1e-6,
            atol=0,
        )
    np.testing.assert_allclose(
        result.weight @ result.estimate, golden(key + ".twfe")[0], rtol=1e-6, atol=0
    )
