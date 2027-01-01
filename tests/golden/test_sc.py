from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest

import prodlift as lift


@pytest.mark.parametrize("basque", [False, True])
def test_sc(
    dataset: Callable[[str], pd.DataFrame], golden: Callable[[str], Any], basque: bool
) -> None:
    if basque:
        df = dataset("basque")
        unit, time, y, target, start = (
            "regionname",
            "year",
            "gdpcap",
            "Basque Country (Pais Vasco)",
            1970,
        )
        df = df[(df[unit] != "Spain (Espana)")].copy()
        ref = golden("synth.basque_outcomes_only")
    else:
        df = dataset("prop99")
        unit, time, y, target, start = "State", "Year", "PacksPerCapita", "California", 1989
        ref = golden("synth.sc_outcomes_only")
    df["g"] = np.where(df[unit] == target, start, 0)
    p = lift.Panel(df, unit, time, y, cohort="g")
    result = lift.synth.sc(p)
    weights = result.tables["weights"].set_index("unit").weight
    path = result.tables["path"]
    att = path.loc[path.time.between(1975, 1997), "gap"].mean() if basque else result.absolute.value
    history = p.arrays().Y[:, p.arrays().periods < start]
    alt = lift.synth.sc(p, match="predictors", predictors=history, v=np.eye(history.shape[1]))
    np.testing.assert_allclose(alt.tables["weights"].weight, weights, atol=1e-10)
    assert att == pytest.approx(ref["att_1975_1997" if basque else "att"], abs=0.001)
    assert result.meta["pre_rmspe"] == pytest.approx(ref["pre_rmspe"], abs=0.001)
    np.testing.assert_allclose(
        weights, [ref["weights"].get(i, 0) for i in weights.index], atol=0.005, rtol=0
    )
    if not basque:
        assert result.tables["path"].gap.iloc[-1] == pytest.approx(ref["effect_2000"], abs=0.001)
        assert result.tables["placebo"].rmspe_ratio.iloc[0] == pytest.approx(
            golden("synth.placebo_in_space.rmspe_ratio"), abs=0.001
        )
        assert result.p_value == golden("synth.placebo_in_space.p")
    print(target, att, result.meta["pre_rmspe"], result.p_value)
